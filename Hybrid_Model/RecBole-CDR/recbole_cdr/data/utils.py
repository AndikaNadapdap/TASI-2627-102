# @Time   : 2022/3/11
# @Author : Zihan Lin
# @Email  : zhlin@ruc.edu.cn
# UPDATE
# @Time   : 2022/4/9
# @Author : Gaowei Zhang
# @email  : 1462034631@qq.com

"""
recbole_cdr.data.utils
########################
"""

import importlib
import os
import pickle
import numpy as np
from logging import getLogger
from sklearn.model_selection import KFold

from recbole.data.dataloader import NegSampleEvalDataLoader
from recbole.data.utils import load_split_dataloaders, save_split_dataloaders, create_samplers
from recbole.utils import set_color
from recbole.utils.argument_list import dataset_arguments

from recbole_cdr.data.dataloader import *
from recbole_cdr.sampler import CrossDomainSourceSampler
from recbole_cdr.utils import ModelType


def create_dataset(config):
    """Create cross domain dataset.
    If :attr:`config['dataset_save_path']` file exists and
    its :attr:`config` of dataset is equal to current :attr:`config` of dataset.
    It will return the saved dataset in :attr:`config['dataset_save_path']`.

    Args:
        config (CDRConfig): An instance object of Config, used to record parameter information.

    Returns:
        Dataset: Constructed dataset.
    """
    dataset_module = importlib.import_module('recbole_cdr.data.dataset')
    if hasattr(dataset_module, config['model'] + 'Dataset'):
        dataset_class = getattr(dataset_module, config['model'] + 'Dataset')
    else:
        model_type = config['MODEL_TYPE']
        type2class = {
            ModelType.CROSSDOMAIN: 'CrossDomainDataset'
        }
        dataset_class = getattr(dataset_module, type2class[model_type])

    default_file = os.path.join(config['checkpoint_dir'], f'{config["dataset"]}-{dataset_class.__name__}.pth')
    file = config['dataset_save_path'] or default_file
    if os.path.exists(file):
        with open(file, 'rb') as f:
            dataset = pickle.load(f)
        dataset_args_unchanged = True
        for arg in dataset_arguments + ['seed', 'repeatable']:
            if config[arg] != dataset.config[arg]:
                dataset_args_unchanged = False
                break
        if dataset_args_unchanged:
            logger = getLogger()
            logger.info(set_color('Load filtered dataset from', 'pink') + f': [{file}]')
            return dataset

    dataset = dataset_class(config)
    if config['save_dataset']:
        dataset.save()
    return dataset


def data_preparation(config, dataset):
    """Split the dataset by :attr:`config['eval_args']` and create training, validation and test dataloader.

    Note:
        If we can load split dataloaders by :meth:`load_split_dataloaders`, we will not create new split dataloaders.

    Args:
        config (CDRConfig): An instance object of Config, used to record parameter information.
        dataset (CrossDomainDataset): An instance object of Dataset, which contains all interaction records.

    Returns:
        tuple:
            - train_data (AbstractDataLoader): The dataloader for training.
            - valid_data (AbstractDataLoader): The dataloader for validation.
            - test_data (AbstractDataLoader): The dataloader for testing.
    """
    try:
        if config['num_workers'] is None:
            config['num_workers'] = 0
    except KeyError:
        config['num_workers'] = 0
    dataloaders = load_split_dataloaders(config)
    if dataloaders is not None:
        train_data, valid_data, test_data = dataloaders
    else:
        built_datasets = dataset.build()

        source_train_dataset, source_valid_dataset, target_train_dataset, \
            target_valid_dataset, target_test_dataset = built_datasets

        target_train_sampler, target_valid_sampler, target_test_sampler = \
            create_samplers(config, dataset.target_domain_dataset, built_datasets[2:])

        if source_valid_dataset is not None:
            source_train_sampler, source_valid_sampler = create_source_samplers(config, dataset, built_datasets[:2])
            source_valid_data = get_dataloader(config, 'evaluation', 'source')(config, dataset, source_valid_dataset, source_valid_sampler, shuffle=False)
            target_valid_data = get_dataloader(config, 'evaluation', 'target')(config, target_valid_dataset, target_valid_sampler, shuffle=False)

            valid_data = (source_valid_data, target_valid_data)
        else:
            source_train_sampler = CrossDomainSourceSampler('train', dataset, config['train_neg_sample_args']['distribution']).set_phase('train')
            valid_data = get_dataloader(config, 'evaluation', 'target')(config, target_valid_dataset, target_valid_sampler, shuffle=False)

        train_data = get_dataloader(config, 'train', 'target')(config, dataset, source_train_dataset, source_train_sampler,
                                                           target_train_dataset, target_train_sampler, shuffle=True)

        test_data = get_dataloader(config, 'evaluation', 'target')(config, target_test_dataset, target_test_sampler, shuffle=False)

        if config['save_dataloaders']:
            save_split_dataloaders(config, dataloaders=(train_data, valid_data, test_data))

    logger = getLogger()
    logger.info(
        set_color('[Training]: ', 'pink') + set_color('train_batch_size', 'cyan') + ' = ' +
        set_color(f'[{config["train_batch_size"]}]', 'yellow') + set_color(' negative sampling', 'cyan') + ': ' +
        set_color(f'[{config["neg_sampling"]}]', 'yellow')
    )
    logger.info(
        set_color('[Evaluation]: ', 'pink') + set_color('eval_batch_size', 'cyan') + ' = ' +
        set_color(f'[{config["eval_batch_size"]}]', 'yellow') + set_color(' eval_args', 'cyan') + ': ' +
        set_color(f'[{config["eval_args"]}]', 'yellow')
    )
    return train_data, valid_data, test_data


def get_dataloader(config, phase, domain='target'):
    """Return a dataloader class according to :attr:`config` and :attr:`phase`.

    Args:
        config (Config): An instance object of Config, used to record parameter information.
        phase (str): The stage of dataloader. It can only take two values: 'train' or 'evaluation'.
        domain (str): The domain of Evaldataloader. It can only take two values: 'source' or 'target'.

    Returns:
        type: The dataloader class that meets the requirements in :attr:`config` and :attr:`phase`.
    """
    model_type = config['MODEL_TYPE']
    if phase == 'train':
        if model_type == ModelType.CROSSDOMAIN:
            return CrossDomainDataloader
    else:
        if domain == 'source':
            return CrossDomainFullSortEvalDataLoader
            
        eval_args = config['eval_neg_sample_args'] if config['eval_neg_sample_args'] else {'strategy': 'full'}
        eval_strategy = eval_args['strategy']
        
        if eval_strategy in {'none', 'by'}:
            return NegSampleEvalDataLoader
        elif eval_strategy == 'full':
            return FullSortEvalDataLoader


def create_source_samplers(config, dataset, built_datasets):
    """Create sampler for training, validation and testing.

    Args:
        config (Config): An instance object of Config, used to record parameter information.
        dataset (Dataset): An instance object of Dataset, which contains all interaction records.
        built_datasets (list of Dataset): A list of split Dataset, which contains dataset for
            training, validation and testing.

    Returns:
        tuple:
            - train_sampler (AbstractSampler): The sampler for training.
            - valid_sampler (AbstractSampler): The sampler for validation.
    """
    phases = ['train', 'valid']
    train_neg_sample_args = config['train_neg_sample_args']
    eval_neg_sample_args = config['eval_neg_sample_args']

    sampler = CrossDomainSourceSampler(phases, dataset, built_datasets, train_neg_sample_args['distribution'])
    train_sampler = sampler.set_phase('train')

    sampler = CrossDomainSourceSampler(phases, dataset, built_datasets, eval_neg_sample_args['distribution'])
    valid_sampler = sampler.set_phase('valid')

    return train_sampler, valid_sampler

def create_cross_validation_splits(dataset, k_fold, seed):
    """Create cross-validation splits for cross-domain dataset.
    
    Args:
        dataset (CrossDomainDataset): The cross-domain dataset to split.
        k_fold (int): Number of folds for cross-validation.
        seed (int): Random seed for reproducible splits.
    
    Returns:
        list: List of fold indices, where each element is a tuple of (train_indices, test_indices).
    """
    logger = getLogger()
    logger.info(set_color(f'Creating {k_fold}-fold cross-validation splits', 'blue'))
    
    # Initialize KFold
    kfold = KFold(n_splits=k_fold, shuffle=True, random_state=seed)
    
    # Get target domain interactions for splitting (main focus in CDR)
    target_interactions = dataset.target_domain_dataset.inter_feat
    
    # Get the number of interactions
    if hasattr(target_interactions, 'shape'):
        n_interactions = target_interactions.shape[0]
    elif hasattr(target_interactions, '__len__'):
        n_interactions = len(target_interactions)
    else:
        raise ValueError("Unable to determine the number of interactions in the target domain dataset")
    
    logger.info(set_color(f'Total interactions in target domain: {n_interactions}', 'cyan'))
    
    # Create splits based on the number of interactions
    splits = []
    for fold_idx, (train_idx, test_idx) in enumerate(kfold.split(np.arange(n_interactions))):
        splits.append((train_idx, test_idx))
        logger.info(set_color(f'Fold {fold_idx + 1}: ', 'cyan') + 
                   f'Train: {len(train_idx)}, Test: {len(test_idx)}')
    
    return splits

def create_fold_dataset(original_dataset, train_indices, test_indices, validation_split=0.2):
    """Create a dataset for a specific fold in cross-validation.
    
    Args:
        original_dataset (CrossDomainDataset): Original dataset to split.
        train_indices (numpy.ndarray): Indices for training data.
        test_indices (numpy.ndarray): Indices for test data.
        validation_split (float): Fraction of training data to use for validation.
    
    Returns:
        CrossDomainDataset: Dataset configured for the specific fold.
    """
    import copy
    
    # Create a deep copy of the original dataset
    fold_dataset = copy.deepcopy(original_dataset)
    
    # Split train_indices into actual train and validation
    train_indices_copy = train_indices.copy()
    np.random.shuffle(train_indices_copy)
    val_size = int(len(train_indices_copy) * validation_split)
    val_indices = train_indices_copy[:val_size]
    actual_train_indices = train_indices_copy[val_size:]
    
    # Get target domain interaction features
    target_inter_feat = fold_dataset.target_domain_dataset.inter_feat
    
    # Handle both pandas DataFrame and torch Tensor cases
    if hasattr(target_inter_feat, 'iloc'):  # pandas DataFrame
        # Use iloc for integer-location based indexing
        fold_dataset.target_domain_dataset.train_inter_feat = target_inter_feat.iloc[actual_train_indices].reset_index(drop=True)
        fold_dataset.target_domain_dataset.valid_inter_feat = target_inter_feat.iloc[val_indices].reset_index(drop=True)
        fold_dataset.target_domain_dataset.test_inter_feat = target_inter_feat.iloc[test_indices].reset_index(drop=True)
    else:  # torch Tensor or numpy array
        # Use direct indexing
        fold_dataset.target_domain_dataset.train_inter_feat = target_inter_feat[actual_train_indices]
        fold_dataset.target_domain_dataset.valid_inter_feat = target_inter_feat[val_indices]
        fold_dataset.target_domain_dataset.test_inter_feat = target_inter_feat[test_indices]
    
    # Update dataset statistics if the method exists
    if hasattr(fold_dataset.target_domain_dataset, '_update_split_statistics'):
        fold_dataset.target_domain_dataset._update_split_statistics()
    
    # Update inter_feat to reflect the new combined data
    if hasattr(target_inter_feat, 'iloc'):  # pandas DataFrame
        combined_indices = np.concatenate([actual_train_indices, val_indices, test_indices])
        fold_dataset.target_domain_dataset.inter_feat = target_inter_feat.iloc[combined_indices].reset_index(drop=True)
    else:  # torch Tensor or numpy array
        combined_indices = np.concatenate([actual_train_indices, val_indices, test_indices])
        fold_dataset.target_domain_dataset.inter_feat = target_inter_feat[combined_indices]
    
    return fold_dataset


def data_preparation_for_fold(config, dataset, fold_idx, cv_splits):
    """Prepare data loaders for a specific fold in cross-validation.
    
    Args:
        config (CDRConfig): Configuration object.
        dataset (CrossDomainDataset): Original dataset.
        fold_idx (int): Current fold index.
        cv_splits (list): List of cross-validation splits.
    
    Returns:
        tuple: (train_data, valid_data, test_data) for the specific fold.
    """
    logger = getLogger()
    
    train_indices, test_indices = cv_splits[fold_idx]
    
    # Create fold-specific dataset
    fold_dataset = create_fold_dataset(dataset, train_indices, test_indices)
    
    # Use standard data preparation for this fold
    return data_preparation(config, fold_dataset)


def cross_validation_data_preparation(config, dataset):
    """Prepare all data splits for cross-validation.
    
    Args:
        config (CDRConfig): Configuration object with cross-validation settings.
        dataset (CrossDomainDataset): Dataset to split for cross-validation.
    
    Returns:
        list: List of tuples, each containing (train_data, valid_data, test_data) for each fold.
    """
    logger = getLogger()
    k_fold = config['k_fold']
    
    logger.info(set_color(f'Preparing cross-validation data for {k_fold} folds', 'blue'))
    
    # Create cross-validation splits
    cv_splits = create_cross_validation_splits(dataset, k_fold, config['seed'])
    
    # Prepare data for each fold
    fold_data_list = []
    for fold_idx in range(k_fold):
        logger.info(set_color(f'Preparing fold {fold_idx + 1}/{k_fold}...', 'cyan'))
        fold_data = data_preparation_for_fold(config, dataset, fold_idx, cv_splits)
        fold_data_list.append(fold_data)
        
        # Log fold information in a cleaner format
        train_data, valid_data, test_data = fold_data
        valid_batches = len(valid_data) if not isinstance(valid_data, tuple) else len(valid_data[1])
        logger.info(set_color(f'Fold {fold_idx + 1} prepared: ', 'green') + 
                   f'Train={len(train_data)}, Valid={valid_batches}, Test={len(test_data)} batches')
    
    logger.info(set_color('All folds prepared successfully', 'green'))
    return fold_data_list