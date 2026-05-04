"""
Neo4j Client Module

Provides connection and basic operations for Neo4j database.
"""

import os
from neo4j import GraphDatabase
from neo4j.exceptions import ClientError, AuthError
from typing import Dict, List, Any, Optional
import logging
from contextlib import contextmanager
from dotenv import load_dotenv

logger = logging.getLogger(__name__)


class Neo4jClient:
    """
    Neo4j database client for graph operations
    """
    
    def __init__(self, config: Dict):
        """
        Initialize Neo4j client
        
        Args:
            config: Configuration dictionary with Neo4j settings
        """
        load_dotenv()

        self.config = config.get('neo4j', {})
        mode = self._resolve_mode(config)
        self.mode = mode
        suffix = self._mode_suffix(mode)
        profile_cfg = self._resolve_profile_config(mode)

        self.uri = (
            os.getenv(f'NEO4J_URI{suffix}')
            or os.getenv('NEO4J_URI')
            or profile_cfg.get('uri')
            or self.config.get('uri')
        )
        self.user = (
            os.getenv(f'NEO4J_USERNAME{suffix}')
            or os.getenv(f'NEO4J_USER{suffix}')
            or os.getenv('NEO4J_USERNAME')
            or os.getenv('NEO4J_USER')
            or profile_cfg.get('user')
            or self.config.get('user')
        )
        self.password = (
            os.getenv(f'NEO4J_PASSWORD{suffix}')
            or os.getenv('NEO4J_PASSWORD')
            or profile_cfg.get('password')
            or self.config.get('password')
        )
        self.database = (
            os.getenv(f'NEO4J_DATABASE{suffix}')
            or os.getenv('NEO4J_DATABASE')
            or profile_cfg.get('database')
            or self.config.get('database', 'neo4j')
        )

        if mode:
            logger.info("Neo4j mode/profile active: %s", mode)

        if not self.uri or not self.user or not self.password:
            raise ValueError(
                "Neo4j credentials are missing. "
                "Set NEO4J_URI, NEO4J_USERNAME (or NEO4J_USER), and "
                "NEO4J_PASSWORD in .env."
            )
        
        self.driver = None

    @staticmethod
    def _resolve_mode(config: Dict) -> str:
        """Resolve runtime mode for profile selection: 's' or 'ss'."""
        runtime_mode = str(config.get('runtime', {}).get('mode', '')).strip().lower()
        graph_mode = str(config.get('graph_mode', '')).strip().lower()
        env_mode = str(os.getenv('GRAPH_MODE', '')).strip().lower()
        neo4j_profile = str(config.get('neo4j', {}).get('active_profile', '')).strip().lower()

        for candidate in [env_mode, runtime_mode, graph_mode, neo4j_profile]:
            if candidate in {'s', 'ss'}:
                return candidate
        return ''

    @staticmethod
    def _mode_suffix(mode: str) -> str:
        if mode == 's':
            return '_S'
        if mode == 'ss':
            return '_SS'
        return ''

    def _resolve_profile_config(self, mode: str) -> Dict:
        """Return mode-specific neo4j profile config if available."""
        if not mode:
            return {}

        profiles = self.config.get('profiles', {})
        if isinstance(profiles, dict) and isinstance(profiles.get(mode), dict):
            return profiles.get(mode, {})

        # Backward-compatible alternative shape: neo4j: {s: {...}, ss: {...}}
        candidate = self.config.get(mode)
        if isinstance(candidate, dict):
            return candidate

        return {}

    def _is_database_not_found(self, error: Exception) -> bool:
        """Return True if Neo4j reports configured database does not exist."""
        return isinstance(error, ClientError) and "DatabaseNotFound" in str(error)

    def _try_query_with_database_fallback(
        self,
        query: str,
        parameters: Optional[Dict] = None,
        write: bool = False,
    ) -> List[Dict]:
        """
        Run query on configured DB, fallback to `neo4j` when DB is missing.

        This supports environments (e.g., Aura free tier) where only the
        default `neo4j` database exists.
        """
        try:
            with self.session() as session:
                result = session.run(query, parameters or {})
                if write:
                    return []
                return [record.data() for record in result]
        except Exception as e:
            if not self._is_database_not_found(e):
                raise

            if self.database == 'neo4j':
                raise

            original_db = self.database
            self.database = 'neo4j'
            logger.warning(
                "Database '%s' not found. Falling back to default database 'neo4j'.",
                original_db,
            )

            with self.session() as session:
                result = session.run(query, parameters or {})
                if write:
                    return []
                return [record.data() for record in result]
        
    def connect(self):
        """Establish connection to Neo4j database"""
        try:
            self.driver = GraphDatabase.driver(
                self.uri,
                auth=(self.user, self.password)
            )
            # Test connection
            self.driver.verify_connectivity()
            logger.info(f"Connected to Neo4j at {self.uri}")
        except AuthError as e:
            suffix = self._mode_suffix(getattr(self, 'mode', ''))
            env_hint = (
                f"NEO4J_URI{suffix}, NEO4J_USERNAME{suffix} (or NEO4J_USER{suffix}), "
                f"NEO4J_PASSWORD{suffix}, NEO4J_DATABASE{suffix}"
                if suffix else
                "NEO4J_URI, NEO4J_USERNAME (or NEO4J_USER), NEO4J_PASSWORD, NEO4J_DATABASE"
            )
            logger.error(
                "Neo4j authentication failed for mode '%s'. "
                "Please verify environment variables: %s",
                getattr(self, 'mode', '') or 'default',
                env_hint,
            )
            raise
        except Exception as e:
            logger.error(f"Failed to connect to Neo4j: {e}")
            raise
    
    def close(self):
        """Close database connection"""
        if self.driver:
            self.driver.close()
            logger.info("Neo4j connection closed")
    
    @contextmanager
    def session(self):
        """Context manager for database session"""
        session = self.driver.session(database=self.database)
        try:
            yield session
        finally:
            session.close()
    
    def execute_query(self, query: str, parameters: Optional[Dict] = None) -> List[Dict]:
        """
        Execute a Cypher query
        
        Args:
            query: Cypher query string
            parameters: Query parameters
            
        Returns:
            List of result records as dictionaries
        """
        return self._try_query_with_database_fallback(
            query=query,
            parameters=parameters,
            write=False,
        )
    
    def execute_write(self, query: str, parameters: Optional[Dict] = None):
        """
        Execute a write query
        
        Args:
            query: Cypher query string
            parameters: Query parameters
        """
        self._try_query_with_database_fallback(
            query=query,
            parameters=parameters,
            write=True,
        )
    
    def execute_batch(self, queries: List[tuple[str, Dict]]):
        """
        Execute multiple queries in a transaction
        
        Args:
            queries: List of (query, parameters) tuples
        """
        with self.session() as session:
            with session.begin_transaction() as tx:
                for query, params in queries:
                    tx.run(query, params)
                tx.commit()
    
    def clear_database(self):
        """Clear all nodes and relationships from database"""
        logger.warning("Clearing all data from Neo4j database...")
        
        # Delete all relationships first
        self.execute_write("MATCH ()-[r]->() DELETE r")
        
        # Delete all nodes
        self.execute_write("MATCH (n) DELETE n")
        
        logger.info("Database cleared")
    
    def create_indexes(self):
        """Create indexes for better query performance"""
        logger.info("Creating indexes...")
        
        indexes = [
            "CREATE INDEX user_id_index IF NOT EXISTS FOR (u:User) ON (u.user_id)",
            "CREATE INDEX item_id_index IF NOT EXISTS FOR (i:Item) ON (i.item_id)",
            "CREATE INDEX item_domain_index IF NOT EXISTS FOR (i:Item) ON (i.domain)",
            "CREATE INDEX entity_id_index IF NOT EXISTS FOR (e:Entity) ON (e.entity_id)",
            "CREATE INDEX attribute_name_index IF NOT EXISTS FOR (a:Attribute) ON (a.name)",
            "CREATE INDEX region_id_index IF NOT EXISTS FOR (r:Region) ON (r.region_id)",
        ]
        
        for idx_query in indexes:
            try:
                self.execute_write(idx_query)
            except Exception as e:
                logger.warning(f"Index creation warning: {e}")
        
        logger.info("Indexes created")
    
    def get_database_stats(self) -> Dict:
        """
        Get statistics about the database
        
        Returns:
            Dictionary with node and relationship counts
        """
        stats = {}
        
        # Count nodes by label
        node_query = """
        MATCH (n)
        RETURN labels(n)[0] as label, count(n) as count
        """
        node_results = self.execute_query(node_query)
        stats['nodes'] = {r['label']: r['count'] for r in node_results}
        
        # Count relationships by type
        rel_query = """
        MATCH ()-[r]->()
        RETURN type(r) as type, count(r) as count
        """
        rel_results = self.execute_query(rel_query)
        stats['relationships'] = {r['type']: r['count'] for r in rel_results}
        
        return stats
    
    def verify_graph_integrity(self) -> Dict[str, Any]:
        """
        Verify graph integrity and return diagnostics
        
        Returns:
            Dictionary with integrity checks
        """
        checks = {}
        
        # Check for orphaned nodes (nodes with no relationships)
        orphan_query = """
        MATCH (n)
        WHERE NOT (n)--()
        RETURN labels(n)[0] as label, count(n) as count
        """
        orphan_results = self.execute_query(orphan_query)
        checks['orphaned_nodes'] = {r['label']: r['count'] for r in orphan_results} if orphan_results else {}
        
        # Check for duplicate user-item interactions
        dup_query = """
        MATCH (u:User)-[r:INTERACTED]->(i:Item)
        WITH u, i, count(r) as rel_count
        WHERE rel_count > 1
        RETURN count(*) as duplicates
        """
        dup_results = self.execute_query(dup_query)
        checks['duplicate_interactions'] = dup_results[0]['duplicates'] if dup_results else 0
        
        return checks
    
    def __enter__(self):
        """Context manager entry"""
        self.connect()
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        """Context manager exit"""
        self.close()
