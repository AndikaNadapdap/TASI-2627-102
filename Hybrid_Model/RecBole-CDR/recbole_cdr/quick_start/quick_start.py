# @Time   : 2022/3/12
# @Author : zihan Lin
# @Email  : zhlin@ruc.edu.cn

"""
recbole_cdr.quick_start
########################
"""
import logging
from logging import getLogger
import torch
import numpy as np

from recbole.utils import init_logger, init_seed, set_color

from recbole_cdr.config import CDRConfig
from recbole_cdr.data import create_dataset, data_preparation, cross_validation_data_preparation 
from recbole_cdr.utils import get_model, get_trainer


def run_recbole_cdr(model=None, config_file_list=None, config_dict=None, saved=True):
    r""" A fast running api, which includes the complete process of
    training and testing a model on a specified dataset

    Args:
        model (str, optional): Model name. Defaults to ``None``.
        config_file_list (list, optional): Config files used to modify experiment parameters. Defaults to ``None``.
        config_dict (dict, optional): Parameters dictionary used to modify experiment parameters. Defaults to ``None``.
        saved (bool, optional): Whether to save the model. Defaults to ``True``.
    """
    # configurations initialization
    config = CDRConfig(model=model, config_file_list=config_file_list, config_dict=config_dict)

    
    init_seed(config['seed'], config['reproducibility'])
    # logger initialization
    init_logger(config)
    logger = getLogger()
    logger.info(config)

    # dataset filtering
    dataset = create_dataset(config)
    logger.info(dataset)
    
    
    # # dataset splitting
    # train_data, valid_data, test_data = data_preparation(config, dataset)

    # # model loading and initialization
    # init_seed(config['seed'], config['reproducibility'])
    # model = get_model(config['model'])(config, train_data.dataset).to(config['device'])
    # logger.info(model)
    # # trainer loading and initialization
    # trainer = get_trainer(config['MODEL_TYPE'], config['model'])(config, model)

    # # model training
    # best_valid_score, best_valid_result = trainer.fit(
    #     train_data, valid_data, saved=saved, show_progress=config['show_progress']
    # )

    # # model evaluation
    # test_result = trainer.evaluate(test_data, load_best_model=saved, show_progress=config['show_progress'])

    # logger.info(set_color('best valid ', 'yellow') + f': {best_valid_result}')
    # logger.info(set_color('test result', 'yellow') + f': {test_result}')

    # return {
    #     'best_valid_score': best_valid_score,
    #     'valid_score_bigger': config['valid_metric_bigger'],
    #     'best_valid_result': best_valid_result,
    #     'test_result': test_result
    # }
    
    # Check if cross-validation is enabled
    if config['cross_validation']:
        return run_cross_validation(config, dataset, saved)
    else:
        return run_single_experiment(config, dataset, saved)
    
def run_single_experiment(config, dataset, saved=True):
    """Run a single experiment without cross-validation"""
    logger = getLogger()
    
    # dataset splitting
    train_data, valid_data, test_data = data_preparation(config, dataset)

    # model loading and initialization
    init_seed(config['seed'], config['reproducibility'])
    model = get_model(config['model'])(config, train_data.dataset).to(config['device'])
    logger.info(model)
    
    # trainer loading and initialization
    trainer = get_trainer(config['MODEL_TYPE'], config['model'])(config, model)

    # model training
    best_valid_score, best_valid_result = trainer.fit(
        train_data, valid_data, saved=saved, show_progress=config['show_progress']
    )

    # model evaluation
    test_result = trainer.evaluate(test_data, load_best_model=saved, show_progress=config['show_progress'])

    logger.info(set_color('best valid ', 'yellow') + f': {best_valid_result}')
    logger.info(set_color('test result', 'yellow') + f': {test_result}')

    return {
        'best_valid_score': best_valid_score,
        'valid_score_bigger': config['valid_metric_bigger'],
        'best_valid_result': best_valid_result,
        'test_result': test_result
    }
    
def run_cross_validation(config, dataset, saved=True):
    """Run cross-validation experiment using modular approach"""
    logger = getLogger()
    k_fold = config['k_fold']
    
    logger.info(set_color(f'Starting {k_fold}-fold cross-validation', 'blue'))
    
    # Prepare all fold data using modular function
    fold_data_list = cross_validation_data_preparation(config, dataset)
    
    # Store results for each fold
    fold_results = []
    best_valid_scores = []
    test_results = []
    
    for fold_idx, (train_data, valid_data, test_data) in enumerate(fold_data_list):
        logger.info(set_color(f'=== Fold {fold_idx + 1}/{k_fold} ===', 'green'))
        
        # Reset seed for each fold for reproducibility
        init_seed(config['seed'] + fold_idx, config['reproducibility'])
        
        # model loading and initialization
        model = get_model(config['model'])(config, train_data.dataset).to(config['device'])
        
        # trainer loading and initialization
        trainer = get_trainer(config['MODEL_TYPE'], config['model'])(config, model)
        
        # model training
        best_valid_score, best_valid_result = trainer.fit(
            train_data, valid_data, 
            saved=saved and (fold_idx == 0),  # Only save the first fold's model
            show_progress=config['show_progress']
        )
        
        # model evaluation
        test_result = trainer.evaluate(
            test_data, 
            load_best_model=saved and (fold_idx == 0),
            show_progress=config['show_progress']
        )
        
        # Store results
        fold_results.append({
            'fold': fold_idx + 1,
            'best_valid_score': best_valid_score,
            'best_valid_result': best_valid_result,
            'test_result': test_result
        })
        best_valid_scores.append(best_valid_score)
        test_results.append(test_result)
        
        # Log results in the same format as single experiment
        logger.info(set_color('best valid ', 'yellow') + f': {best_valid_result}')
        logger.info(set_color('test result', 'yellow') + f': {test_result}')
    
    # Calculate cross-validation statistics
    mean_valid_score = np.mean(best_valid_scores)
    std_valid_score = np.std(best_valid_scores)
    
    # Calculate mean test results across folds
    mean_test_result = {}
    std_test_result = {}
    
    if test_results:
        for metric in test_results[0]:
            metric_values = [result[metric] for result in test_results]
            mean_test_result[metric] = np.mean(metric_values)
            std_test_result[metric] = np.std(metric_values)
    
    # Convert to OrderedDict for consistent formatting
    from collections import OrderedDict
    mean_test_result_ordered = OrderedDict(mean_test_result)
    std_test_result_ordered = OrderedDict(std_test_result)
    
    # Log final cross-validation results
    logger.info(set_color('=== Cross-Validation Summary ===', 'red'))

    # Log best valid result
    best_valid_result_ordered = OrderedDict([(k, round(v, 4)) for k, v in mean_test_result.items()])
    logger.info(f'best valid : {best_valid_result_ordered}')

    # Log test result
    test_result_ordered = OrderedDict([(k, round(v, 4)) for k, v in mean_test_result.items()])
    logger.info(f'test result: {test_result_ordered}')
    
    return {
        'cross_validation': True,
        'k_fold': k_fold,
        'fold_results': fold_results,
        'mean_valid_score': mean_valid_score,
        'std_valid_score': std_valid_score,
        'mean_test_result': mean_test_result_ordered,
        'std_test_result': std_test_result_ordered,
        'valid_score_bigger': config['valid_metric_bigger'],
        'best_fold_idx': np.argmax(best_valid_scores) if config['valid_metric_bigger'] else np.argmin(best_valid_scores)
    }

def objective_function(config_dict=None, config_file_list=None, saved=True):
    r""" The default objective_function used in HyperTuning

    Args:
        config_dict (dict, optional): Parameters dictionary used to modify experiment parameters. Defaults to ``None``.
        config_file_list (list, optional): Config files used to modify experiment parameters. Defaults to ``None``.
        saved (bool, optional): Whether to save the model. Defaults to ``True``.
    """

    config = CDRConfig(config_dict=config_dict, config_file_list=config_file_list)
    init_seed(config['seed'], config['reproducibility'])
    logging.basicConfig(level=logging.ERROR)
    dataset = create_dataset(config)
    train_data, valid_data, test_data = data_preparation(config, dataset)
    init_seed(config['seed'], config['reproducibility'])
    model = get_model(config['model'])(config, train_data.dataset).to(config['device'])
    trainer = get_trainer(config['MODEL_TYPE'], config['model'])(config, model)
    best_valid_score, best_valid_result = trainer.fit(train_data, valid_data, verbose=False, saved=saved)
    test_result = trainer.evaluate(test_data, load_best_model=saved)

    return {
        'best_valid_score': best_valid_score,
        'valid_score_bigger': config['valid_metric_bigger'],
        'best_valid_result': best_valid_result,
        'test_result': test_result
    }


def load_data_and_model(model_file):
    r"""Load filtered dataset, split dataloaders and saved model.

    Args:
        model_file (str): The path of saved model file.

    Returns:
        tuple:
            - config (Config): An instance object of Config, which record parameter information in :attr:`model_file`.
            - model (AbstractRecommender): The model load from :attr:`model_file`.
            - dataset (Dataset): The filtered dataset.
            - train_data (AbstractDataLoader): The dataloader for training.
            - valid_data (AbstractDataLoader): The dataloader for validation.
            - test_data (AbstractDataLoader): The dataloader for testing.
    """
    checkpoint = torch.load(model_file)
    config = checkpoint['config']
    init_seed(config['seed'], config['reproducibility'])
    init_logger(config)
    logger = getLogger()
    logger.info(config)

    dataset = create_dataset(config)
    logger.info(dataset)
    train_data, valid_data, test_data = data_preparation(config, dataset)

    init_seed(config['seed'], config['reproducibility'])
    model = get_model(config['model'])(config, train_data.dataset).to(config['device'])
    model.load_state_dict(checkpoint['state_dict'])
    model.load_other_parameter(checkpoint.get('other_parameter'))

    return config, model, dataset, train_data, valid_data, test_data
