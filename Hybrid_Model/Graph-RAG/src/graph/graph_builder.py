"""
Graph Builder Module
Constructs Neo4j graph from split data and knowledge graphs.
"""

import os
from pathlib import Path
from typing import Dict, List
import logging
import pandas as pd

from .neo4j_client import Neo4jClient

logger = logging.getLogger(__name__)


class GraphBuilder:
    REGION_RELATIONS = {'hasDistrict', 'hasRegency'}
    REGION_PREFIXES = ('dis:', 'reg:')

    
    def __init__(self, neo4j_client: Neo4jClient, config: Dict):
        self.client = neo4j_client
        self.config = config
        
        self.raw_dir = Path(config['data']['raw_dir'])
        self.splits_dir = Path(config['data']['splits_dir'])
        
        self.dataset = config['data'].get('dataset', 'parawisata_semantik_spatial')
        self.dataset_dir = self.raw_dir / self.dataset
        
        self.neo4j_import_dir = self._get_neo4j_import_dir()
        self.batch_size = 1000

    def _is_semantic_spatial_mode(self) -> bool:
        mode = str(self.config.get('runtime', {}).get('mode', 'ss')).strip().lower()
        return mode == 'ss'
    
    def _get_neo4j_import_dir(self) -> Path:
        import_dir = os.getenv('NEO4J_IMPORT_DIR')
        
        if import_dir:
            return Path(import_dir)
        
        # Default locations based on OS
        if os.name == 'nt':  # Windows
            default = Path.home() / 'Neo4j' / 'import'
        else:  # Linux/Mac
            default = Path('/var/lib/neo4j/import')
        
        return default
    
    def prepare_csv_files(self):
        logger.info(f"Preparing CSV files in {self.neo4j_import_dir}")
        logger.info(f"Reading from dataset: {self.dataset}")
        
        # Create import directory if it doesn't exist
        self.neo4j_import_dir.mkdir(parents=True, exist_ok=True)
        
        # Get domain configurations
        target_config = self.config['domains']['target']
        source_config = self.config['domains']['source']
        target_folder = target_config['folder']
        source_folder = source_config['folder']
        is_semantic_spatial = self._is_semantic_spatial_mode()
        
        # 1. Copy wisata.item
        src = self.dataset_dir / target_folder / target_config['item_file']
        if src.exists():
            df = pd.read_csv(src, sep='\t')
            df.columns = [col.split(':')[0] for col in df.columns]
            df.to_csv(self.neo4j_import_dir / 'wisata.item', index=False)
            logger.info(f"Prepared wisata.item ({len(df)} items)")
        else:
            logger.error(f"File not found: {src}")
        
        # 2. Copy facility.item
        src = self.dataset_dir / source_folder / source_config['item_file']
        if src.exists():
            df = pd.read_csv(src, sep='\t')
            df.columns = [col.split(':')[0] for col in df.columns]
            df.to_csv(self.neo4j_import_dir / 'facility.item', index=False)
            logger.info(f"Prepared facility.item ({len(df)} items)")
        else:
            logger.error(f"File not found: {src}")
        
        # 3. Copy wisata.train.inter (TRAIN ONLY!)
        src = self.splits_dir / 'wisata.train.inter'
        if src.exists():
            df = pd.read_csv(src, sep='\t')
            df.columns = [col.split(':')[0] for col in df.columns]
            df.to_csv(self.neo4j_import_dir / 'wisata.inter', index=False)
            logger.info(f"Prepared wisata.inter (TRAIN ONLY: {len(df)} interactions)")
        else:
            logger.error(f"File not found: {src}")
        
        # 4. Copy facility.inter (ALL)
        src = self.splits_dir / 'facility.inter'
        if src.exists():
            df = pd.read_csv(src, sep='\t')
            df.columns = [col.split(':')[0] for col in df.columns]
            df.to_csv(self.neo4j_import_dir / 'facility.inter', index=False)
            logger.info(f"Prepared facility.inter (ALL: {len(df)} interactions)")
        else:
            logger.error(f"File not found: {src}")
        
        # 5. Copy wisata.link
        src = self.dataset_dir / target_folder / target_config['link_file']
        if src.exists():
            df = pd.read_csv(src, sep='\t')
            df.columns = [col.split(':')[0] for col in df.columns]
            df.to_csv(self.neo4j_import_dir / 'wisata.link', index=False)
            logger.info(f"Prepared wisata.link ({len(df)} links)")
        else:
            logger.error(f"File not found: {src}")
        
        # 6. Copy facility.link
        src = self.dataset_dir / source_folder / source_config['link_file']
        if src.exists():
            df = pd.read_csv(src, sep='\t')
            df.columns = [col.split(':')[0] for col in df.columns]
            df.to_csv(self.neo4j_import_dir / 'facility.link', index=False)
            logger.info(f"Prepared facility.link ({len(df)} links)")
        else:
            logger.error(f"File not found: {src}")
        
        # 7. Prepare wisata semantic/spatial KG files
        # Prefer already split files if present; fallback to combined wisata.kg.
        wisata_sem_src = self.dataset_dir / target_folder / 'wisata-semantik.kg'
        wisata_spatial_src = self.dataset_dir / target_folder / 'wisata-spatial.kg'
        wisata_combined_src = self.dataset_dir / target_folder / target_config['kg_file']

        if wisata_sem_src.exists() and (wisata_spatial_src.exists() or not is_semantic_spatial):
            df_sem = pd.read_csv(wisata_sem_src, sep='\t')
            df_sem.columns = [col.split(':')[0] for col in df_sem.columns]
            # Keep spatial region relations out of Attribute lane.
            df_sem = df_sem[
                (~df_sem['relation_id'].isin(self.REGION_RELATIONS))
                & (~df_sem['tail_id'].astype(str).str.startswith(self.REGION_PREFIXES))
            ]
            df_sem.to_csv(self.neo4j_import_dir / 'wisata-semantic.kg', index=False)
            logger.info(f"Prepared wisata-semantic.kg ({len(df_sem)} triples)")

            if is_semantic_spatial and wisata_spatial_src.exists():
                df_spatial = pd.read_csv(wisata_spatial_src, sep='\t')
                df_spatial.columns = [col.split(':')[0] for col in df_spatial.columns]
                if 'distance_km' not in df_spatial.columns:
                    df_spatial['distance_km'] = ''
                df_spatial.to_csv(self.neo4j_import_dir / 'wisata-spatial.kg', index=False)
                logger.info(f"Prepared wisata-spatial.kg ({len(df_spatial)} relationships)")
        elif wisata_combined_src.exists():
            df = pd.read_csv(wisata_combined_src, sep='\t')
            df.columns = [col.split(':')[0] for col in df.columns]

            semantic_relations = [
                r for r in df['relation_id'].unique()
                if (r not in self.REGION_RELATIONS) and (not str(r).startswith('nearby'))
            ]
            df_semantic = df[df['relation_id'].isin(semantic_relations)]
            df_semantic = df_semantic[
                ~df_semantic['tail_id'].astype(str).str.startswith(self.REGION_PREFIXES)
            ]
            if len(df_semantic) > 0:
                df_semantic.to_csv(self.neo4j_import_dir / 'wisata-semantic.kg', index=False)
                logger.info(f"Prepared wisata-semantic.kg ({len(df_semantic)} triples)")

            if is_semantic_spatial:
                spatial_relations = [
                    r for r in df['relation_id'].unique()
                    if (r in self.REGION_RELATIONS) or str(r).startswith('nearby')
                ]
                df_spatial = df[df['relation_id'].isin(spatial_relations)]
                if len(df_spatial) > 0:
                    if 'distance_km' not in df_spatial.columns:
                        df_spatial['distance_km'] = ''
                    df_spatial.to_csv(self.neo4j_import_dir / 'wisata-spatial.kg', index=False)
                    logger.info(f"Prepared wisata-spatial.kg ({len(df_spatial)} relationships)")
        else:
            logger.error(f"File not found: {wisata_combined_src}")

        # 8. Prepare facility semantic KG (exclude region relations)
        # Prefer split semantic file if present; fallback to configured combined KG.
        facility_sem_src = self.dataset_dir / source_folder / 'facility-semantik.kg'
        facility_combined_src = self.dataset_dir / source_folder / source_config['kg_file']
        if facility_sem_src.exists():
            df = pd.read_csv(facility_sem_src, sep='\t')
            df.columns = [col.split(':')[0] for col in df.columns]
            df = df[
                (~df['relation_id'].isin(self.REGION_RELATIONS))
                & (~df['tail_id'].astype(str).str.startswith(self.REGION_PREFIXES))
            ]
            df.to_csv(self.neo4j_import_dir / 'facility-semantic.kg', index=False)
            logger.info(f"Prepared facility-semantic.kg ({len(df)} triples)")
        elif facility_combined_src.exists():
            df = pd.read_csv(facility_combined_src, sep='\t')
            df.columns = [col.split(':')[0] for col in df.columns]
            df = df[
                (~df['relation_id'].isin(self.REGION_RELATIONS))
                & (~df['tail_id'].astype(str).str.startswith(self.REGION_PREFIXES))
            ]
            df.to_csv(self.neo4j_import_dir / 'facility-semantic.kg', index=False)
            logger.info(f"Prepared facility-semantic.kg ({len(df)} triples)")
        else:
            logger.error(f"File not found: {facility_combined_src}")

        # 9. Prepare facility spatial KG (district/regency)
        facility_spatial_src = self.dataset_dir / source_folder / 'facility-spatial.kg'
        if is_semantic_spatial:
            if facility_spatial_src.exists():
                df = pd.read_csv(facility_spatial_src, sep='\t')
                df.columns = [col.split(':')[0] for col in df.columns]
                df = df[df['relation_id'].isin(self.REGION_RELATIONS)]
                df.to_csv(self.neo4j_import_dir / 'facility-spatial.kg', index=False)
                logger.info(f"Prepared facility-spatial.kg ({len(df)} relationships)")
            else:
                logger.info("facility-spatial.kg not found, skipping facility region import file")
        
        logger.info(f"\nAll CSV files prepared in {self.neo4j_import_dir}")
        
        # 10. Legacy fallback: copy root wisata-spatial.kg if it exists
        if is_semantic_spatial:
            src = self.raw_dir / 'wisata-spatial.kg'
            if src.exists():
                df = pd.read_csv(src, sep='\t')
                df.columns = [col.split(':')[0] for col in df.columns]
                # Handle missing distance_km
                if 'distance_km' not in df.columns:
                    df['distance_km'] = ''
                df.to_csv(self.neo4j_import_dir / 'wisata-spatial.kg', index=False)
                logger.info(f"Prepared wisata-spatial.kg ({len(df)} relationships)")
    
    def create_constraints(self):
        logger.info("Creating constraints...")

        constraints = [
            "CREATE CONSTRAINT user_unique IF NOT EXISTS FOR (u:User) REQUIRE u.user_id IS UNIQUE",
            "CREATE CONSTRAINT item_unique IF NOT EXISTS FOR (i:Item) REQUIRE i.item_id IS UNIQUE",
            "CREATE CONSTRAINT entity_unique IF NOT EXISTS FOR (e:Entity) REQUIRE e.entity_id IS UNIQUE",
            "CREATE CONSTRAINT attribute_unique IF NOT EXISTS FOR (a:Attribute) REQUIRE a.name IS UNIQUE"
        ]

        if self._is_semantic_spatial_mode():
            constraints.append(
                "CREATE CONSTRAINT region_unique IF NOT EXISTS FOR (r:Region) REQUIRE r.region_id IS UNIQUE"
            )
        
        for constraint in constraints:
            try:
                self.client.execute_write(constraint)
                logger.info(f"{constraint.split()[1]}")
            except Exception as e:
                logger.warning(f"Constraint warning: {e}")
        
        logger.info("Constraints created")
    
    def import_items(self):
        logger.info("Importing items...")
        
        query = """
        UNWIND $items AS item
        MERGE (i:Item {item_id: item.item_id})
        SET i.domain = item.domain,
            i.count_review = item.count_review,
            i.rating = item.rating
        """
        for domain, file_name in [('wisata', 'wisata.item'), ('facility', 'facility.item')]:
            df = self._read_prepared_csv(file_name)
            items = [
                {
                    'item_id': row['item_id'],
                    'domain': domain,
                    'count_review': int(row['count_review']) if pd.notna(row.get('count_review')) else 0,
                    'rating': float(row['rating']) if pd.notna(row.get('rating')) else 0.0,
                }
                for _, row in df.iterrows()
            ]
            self._batch_write(query, 'items', items)
            logger.info(f"Imported {domain} items")
    
    def import_interactions(self):
        logger.info("Importing interactions...")
        logger.info("ONLY using wisata TRAIN data - NO validation or test leakage")
        
        query = """
        UNWIND $interactions AS row
        MERGE (u:User {user_id: row.user_id})
        MERGE (i:Item {item_id: row.item_id})
        MERGE (u)-[r:INTERACTED]->(i)
        SET r.rating = row.rating,
            r.domain = row.domain
        """

        df_wisata = self._read_prepared_csv('wisata.inter')
        wisata_rows = [
            {
                'user_id': row['user_id'],
                'item_id': row['item_id'],
                'rating': float(row['rating']) if pd.notna(row.get('rating')) else 0.0,
                'domain': 'wisata',
            }
            for _, row in df_wisata.iterrows()
        ]
        self._batch_write(query, 'interactions', wisata_rows)
        
        # Get count
        count_query = """
        MATCH (u:User)-[r:INTERACTED {domain: 'wisata'}]->(i:Item)
        RETURN count(r) as count
        """
        result = self.client.execute_query(count_query)
        count = result[0]['count'] if result else 0
        logger.info(f"Imported {count} wisata TRAIN interactions")
        
        # Facility interactions (ALL)
        logger.info("Using ALL facility interactions (not evaluated)")
        df_facility = self._read_prepared_csv('facility.inter')
        facility_rows = [
            {
                'user_id': row['user_id'],
                'item_id': row['item_id'],
                'rating': float(row['rating']) if pd.notna(row.get('rating')) else 0.0,
                'domain': 'facility',
            }
            for _, row in df_facility.iterrows()
        ]
        self._batch_write(query, 'interactions', facility_rows)
        
        # Get count
        count_query = """
        MATCH (u:User)-[r:INTERACTED {domain: 'facility'}]->(i:Item)
        RETURN count(r) as count
        """
        result = self.client.execute_query(count_query)
        count = result[0]['count'] if result else 0
        logger.info(f"Imported {count} facility interactions")
    
    def import_item_entity_links(self):
        """
        Link Item to Entity (STEP 4)
        """
        logger.info("Linking items to entities...")
        
        query = """
        UNWIND $links AS row
        MERGE (i:Item {item_id: row.item_id})
        MERGE (e:Entity {entity_id: row.entity_id})
        MERGE (i)-[:REFERS_TO]->(e)
        """

        for domain, file_name in [('wisata', 'wisata.link'), ('facility', 'facility.link')]:
            df = self._read_prepared_csv(file_name)
            rows = [
                {'item_id': row['item_id'], 'entity_id': row['entity_id']}
                for _, row in df.iterrows()
            ]
            self._batch_write(query, 'links', rows)
            logger.info(f"Linked {domain} items to entities")
        logger.info("Cross-domain entities now connected through shared Entity nodes")
    
    def import_semantic_kg(self):
        logger.info("Importing semantic knowledge graph")
        
        query = """
        UNWIND $triples AS row
        MERGE (h:Entity {entity_id: row.head_id})
        MERGE (a:Attribute {name: row.tail_id})
        MERGE (h)-[r:HAS_ATTRIBUTE]->(a)
        SET r.relation = row.relation_id
        """

        for domain, file_name in [('wisata', 'wisata-semantic.kg'), ('facility', 'facility-semantic.kg')]:
            df = self._read_prepared_csv(file_name)
            rows = [
                {
                    'head_id': str(row['head_id']),
                    'relation_id': str(row['relation_id']),
                    'tail_id': str(row['tail_id']),
                }
                for _, row in df.iterrows()
            ]
            self._batch_write(query, 'triples', rows)
            logger.info(f"Imported {domain} semantic KG")
        logger.info("Attributes now serve as semantic bridges across entities")
    
    def import_spatial_kg(self):
        if not self._is_semantic_spatial_mode():
            logger.info("Mode s detected, skipping spatial knowledge graph import")
            return

        logger.info("Importing spatial knowledge graph (regions)")
        
        query = """
        UNWIND $regions AS row
        MERGE (e:Entity {entity_id: row.head_id})
        MERGE (r:Region {region_id: row.tail_id})
        MERGE (e)-[rel:LOCATED_IN]->(r)
        SET rel.type = row.relation_id
        """

        df_wisata = self._read_prepared_csv('wisata-spatial.kg')
        wisata_rows = [
            {
                'head_id': str(row['head_id']),
                'relation_id': str(row['relation_id']),
                'tail_id': str(row['tail_id']),
            }
            for _, row in df_wisata.iterrows()
            if str(row.get('relation_id')) in self.REGION_RELATIONS
        ]
        self._batch_write(query, 'regions', wisata_rows)

        # Also import facility district/regency if available.
        try:
            df_facility = self._read_prepared_csv('facility-spatial.kg')
            facility_rows = [
                {
                    'head_id': str(row['head_id']),
                    'relation_id': str(row['relation_id']),
                    'tail_id': str(row['tail_id']),
                }
                for _, row in df_facility.iterrows()
                if str(row.get('relation_id')) in self.REGION_RELATIONS
            ]
            self._batch_write(query, 'regions', facility_rows)
        except Exception as e:
            logger.info(f"Skipping facility-spatial.kg import: {e}")

        # Safety net: move any region-like Attribute links into Region nodes.
        reclassify_query = """
        MATCH (e:Entity)-[r:HAS_ATTRIBUTE]->(a:Attribute)
        WHERE a.name STARTS WITH 'dis:' OR a.name STARTS WITH 'reg:'
        MERGE (region:Region {region_id: a.name})
        MERGE (e)-[:LOCATED_IN {
            type: CASE WHEN a.name STARTS WITH 'dis:' THEN 'hasDistrict' ELSE 'hasRegency' END
        }]->(region)
        DELETE r
        """
        self.client.execute_write(reclassify_query)

        cleanup_query = """
        MATCH (a:Attribute)
        WHERE (a.name STARTS WITH 'dis:' OR a.name STARTS WITH 'reg:')
          AND NOT ()-[:HAS_ATTRIBUTE]->(a)
        DELETE a
        """
        self.client.execute_write(cleanup_query)
        
        # Get counts
        count_query = """
        MATCH (e:Entity)-[:LOCATED_IN]->(r:Region)
        RETURN count(DISTINCT r) as regions, count(*) as links
        """
        result = self.client.execute_query(count_query)
        if result:
            logger.info(f"Imported {result[0]['links']} location links to {result[0]['regions']} regions")
        logger.info("Regions now serve as spatial hubs")
    
    def import_nearby_relationships(self):
        if not self._is_semantic_spatial_mode():
            logger.info("Mode s detected, skipping nearby relationships import")
            return

        logger.info("Importing nearby relationships...")
        
        query = """
        UNWIND $nearby AS row
        MERGE (source:Entity {entity_id: row.head_id})
        MERGE (target:Entity {entity_id: row.tail_id})
        MERGE (source)-[r:NEARBY]->(target)
        SET r.type = row.relation_id,
            r.distance_km = row.distance_km
        """

        df = self._read_prepared_csv('wisata-spatial.kg')
        nearby_rows = [
            {
                'head_id': str(row['head_id']),
                'relation_id': str(row['relation_id']),
                'tail_id': str(row['tail_id']),
                'distance_km': float(row['distance_km']) if pd.notna(row.get('distance_km')) and str(row.get('distance_km')) != '' else None,
            }
            for _, row in df.iterrows()
            if str(row.get('relation_id', '')).startswith('nearby')
        ]
        self._batch_write(query, 'nearby', nearby_rows)
        
        # Get counts by type
        count_query = """
        MATCH ()-[r:NEARBY]->()
        RETURN r.type as type, count(*) as count
        ORDER BY count DESC
        """
        results = self.client.execute_query(count_query)
        
        if results:
            logger.info("Imported nearby relationships:")
            for r in results:
                logger.info(f"  - {r['type']}: {r['count']}")
    
    def verify_graph_structure(self):
        """
        Verify the final graph structure
        """
        logger.info("\nVerifying graph structure...")
        
        # Count nodes
        node_query = """
        MATCH (n)
        RETURN labels(n)[0] as label, count(n) as count
        ORDER BY count DESC
        """
        node_results = self.client.execute_query(node_query)
        
        logger.info("\nNode counts:")
        for r in node_results:
            logger.info(f"  {r['label']}: {r['count']}")
        
        # Count relationships
        rel_query = """
        MATCH ()-[r]->()
        RETURN type(r) as type, count(r) as count
        ORDER BY count DESC
        """
        rel_results = self.client.execute_query(rel_query)
        
        logger.info("\nRelationship counts:")
        for r in rel_results:
            logger.info(f"  {r['type']}: {r['count']}")
        
        # Sample query: wisata with nearby
        sample_query = """
        MATCH (i:Item {domain:'wisata'})-[:REFERS_TO]->(e:Entity)
        OPTIONAL MATCH (e)-[nr:NEARBY {type:'nearbyRestaurant'}]->(r:Entity)
        OPTIONAL MATCH (e)-[na:NEARBY {type:'nearbyAkomodation'}]->(a:Entity)
        WITH i, e, 
             collect(DISTINCT r.entity_id)[..3] AS restaurants,
             collect(DISTINCT a.entity_id)[..3] AS accommodations
        WHERE size(restaurants) > 0 OR size(accommodations) > 0
        RETURN i.item_id, e.entity_id, restaurants, accommodations
        LIMIT 2
        """
        sample_results = self.client.execute_query(sample_query)
        
        if sample_results:
            logger.info("\nSample: Wisata with nearby facilities:")
            for r in sample_results:
                logger.info(f"  {r['i.item_id']} ({r['e.entity_id']})")
                if r['restaurants']:
                    logger.info(f"    Restaurants: {r['restaurants']}")
                if r['accommodations']:
                    logger.info(f"    Accommodations: {r['accommodations']}")
    
    def build_graph(self):
        """
        Build complete graph using LOAD CSV (independent method)
        
        This method orchestrates the entire graph construction process:
        1. Prepare CSV files in Neo4j import directory
        2. Create constraints
        3. Import items from both domains
        4. Import interactions (wisata TRAIN only, facility ALL)
        5. Link items to entities
        6. Import semantic KG
        7. Import spatial KG (regions)
        8. Import nearby relationships
        9. Verify structure
        """
        mode = str(self.config.get('runtime', {}).get('mode', 'ss')).strip().lower()
        is_semantic_spatial = self._is_semantic_spatial_mode()

        logger.info("Building Neo4j Graph using Python batch UNWIND")
        logger.info(f"Runtime mode: {mode}")
        
        # Clear existing data if configured
        if self.config['neo4j'].get('clear_on_build', True):
            logger.info("\nClearing existing database...")
            self.client.clear_database()
        
        try:
            steps = [
                ("Preparing CSV files", self.prepare_csv_files),
                ("Creating constraints", self.create_constraints),
                ("Importing items", self.import_items),
                ("Importing interactions", self.import_interactions),
                ("Linking items to entities", self.import_item_entity_links),
                ("Importing semantic knowledge graph", self.import_semantic_kg),
            ]

            if is_semantic_spatial:
                steps.extend([
                    ("Importing spatial knowledge graph", self.import_spatial_kg),
                    ("Importing nearby relationships", self.import_nearby_relationships),
                ])

            steps.extend([
                ("Verifying graph structure", self.verify_graph_structure),
                ("Creating indexes", self.client.create_indexes),
            ])

            total_steps = len(steps)
            for idx, (title, action) in enumerate(steps, start=1):
                logger.info(f"\n[{idx}/{total_steps}] {title}...")
                action()
            
            # Final statistics
            logger.info("\nFinal Graph Statistics:")
            stats = self.client.get_database_stats()
            logger.info(f"  Total Nodes: {stats['nodes']}")
            logger.info(f"  Total Relationships: {stats['relationships']}")
            
            logger.info("Graph Building Complete!")
            
        except Exception as e:
            logger.error(f"\nError during graph building: {e}")
            raise

    @staticmethod
    def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
        df.columns = [str(col).split(':')[0] for col in df.columns]
        return df

    def _read_prepared_csv(self, filename: str) -> pd.DataFrame:
        path = self.neo4j_import_dir / filename
        if not path.exists():
            raise FileNotFoundError(f"Prepared CSV not found: {path}")
        df = pd.read_csv(path)
        return self._normalize_columns(df)

    def _batch_write(self, query: str, param_key: str, data: List[Dict]):
        for i in range(0, len(data), self.batch_size):
            batch = data[i:i + self.batch_size]
            self.client.execute_write(query, {param_key: batch})
