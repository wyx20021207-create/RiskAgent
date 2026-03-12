# --- START OF FILE graph_visual_with_neo4j_corrected.py ---

import os
import json
import xml.etree.ElementTree as ET
from neo4j import GraphDatabase, exceptions

# Constants
WORKING_DIR = r"D:\论文复现\LightRAG-main\rag_storage"
BATCH_SIZE_NODES = 500  # 可以根据内存适当调整
BATCH_SIZE_EDGES = 100  # 边的处理更复杂，批次可以小一些

# Neo4j connection credentials
NEO4J_URI = "bolt://localhost:7687"
NEO4J_USERNAME = "neo4j"
NEO4J_PASSWORD = "12345678"


def xml_to_json(xml_file):
    try:
        tree = ET.parse(xml_file)
        root = tree.getroot()
        print(f"Root element: {root.tag}, Attributes: {root.attrib}")

        data = {"nodes": [], "edges": []}
        namespace = {"": "http://graphml.graphdrawing.org/xmlns"}

        for node in root.findall(".//node", namespace):
            node_data = {
                "id": node.get("id").strip('"'),
                "entity_type": node.find("./data[@key='d1']", namespace).text.strip('"') if node.find(
                    "./data[@key='d1']", namespace) is not None else "Unknown",
                "description": node.find("./data[@key='d2']", namespace).text if node.find("./data[@key='d2']",
                                                                                           namespace) is not None else "",
                "source_id": node.find("./data[@key='d3']", namespace).text if node.find("./data[@key='d3']",
                                                                                         namespace) is not None else "",
            }
            data["nodes"].append(node_data)

        for edge in root.findall(".//edge", namespace):
            edge_data = {
                "source": edge.get("source").strip('"'),
                "target": edge.get("target").strip('"'),
                "weight": float(edge.find("./data[@key='d5']", namespace).text) if edge.find("./data[@key='d5']",
                                                                                             namespace) is not None else 0.0,
                "description": edge.find("./data[@key='d6']", namespace).text if edge.find("./data[@key='d6']",
                                                                                           namespace) is not None else "",
                "keywords": edge.find("./data[@key='d7']", namespace).text if edge.find("./data[@key='d7']",
                                                                                        namespace) is not None else "",
                "source_id": edge.find("./data[@key='d8']", namespace).text if edge.find("./data[@key='d8']",
                                                                                         namespace) is not None else "",
            }
            data["edges"].append(edge_data)

        print(f"Parsed {len(data['nodes'])} nodes and {len(data['edges'])} edges from XML.")
        return data
    except Exception as e:
        print(f"An error occurred during XML parsing: {e}")
        return None


def create_constraints(tx):
    """Creates constraints and indexes for faster imports and queries."""
    print("Creating constraint and index on :Entity(id)...")
    # 这条命令会同时创建一个唯一性约束和一个索引
    tx.run("CREATE CONSTRAINT entity_id IF NOT EXISTS FOR (e:Entity) REQUIRE e.id IS UNIQUE")


def import_nodes_batch(tx, batch):
    """Imports a single batch of nodes."""
    query = """
    UNWIND $nodes AS node
    // MERGE a node with a base label :Entity and its unique id
    MERGE (e:Entity {id: node.id})
    // Set other properties
    SET e.description = node.description,
        e.source_id = node.source_id,
        e.displayName = node.id // Use id as the initial display name
    // Dynamically set the specific entity type label
    WITH e, node
    CALL apoc.create.addLabels(e, [node.entity_type]) YIELD node AS labeledNode
    RETURN count(*)
    """
    tx.run(query, nodes=batch)


def import_edges_batch(tx, batch):
    """Imports a single batch of edges."""
    query = """
    UNWIND $edges AS edge
    // Use the index on :Entity(id) for fast lookups
    MATCH (source:Entity {id: edge.source})
    MATCH (target:Entity {id: edge.target})
    // Determine relationship type
    WITH source, target, edge,
         REPLACE(SPLIT(edge.keywords, ',')[0], '"', '') AS relType
    // Use APOC to create a dynamic relationship
    CALL apoc.create.relationship(source, relType, {
      weight: edge.weight,
      description: edge.description,
      keywords: edge.keywords,
      source_id: edge.source_id
    }, target) YIELD rel
    RETURN count(*)
    """
    tx.run(query, edges=batch)


def main():
    # Paths
    xml_file = os.path.join(WORKING_DIR, "graph_chunk_entity_relation.graphml")

    # Parse XML data
    json_data = xml_to_json(xml_file)
    if not json_data:
        return

    nodes = json_data.get("nodes", [])
    edges = json_data.get("edges", [])

    # Create a Neo4j driver
    driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USERNAME, NEO4J_PASSWORD))

    try:
        with driver.session() as session:
            # 1. Create constraints and indexes FIRST
            # This is crucial for performance and data integrity.
            session.execute_write(create_constraints)

            # 2. Import nodes in true batches
            print(f"Importing {len(nodes)} nodes in batches of {BATCH_SIZE_NODES}...")
            for i in range(0, len(nodes), BATCH_SIZE_NODES):
                batch = nodes[i: i + BATCH_SIZE_NODES]
                session.execute_write(import_nodes_batch, batch)
                print(f"  - Imported nodes {i + 1} to {min(i + BATCH_SIZE_NODES, len(nodes))}")

            # 3. Import edges in true batches
            print(f"Importing {len(edges)} edges in batches of {BATCH_SIZE_EDGES}...")
            for i in range(0, len(edges), BATCH_SIZE_EDGES):
                batch = edges[i: i + BATCH_SIZE_EDGES]
                session.execute_write(import_edges_batch, batch)
                print(f"  - Imported edges {i + 1} to {min(i + BATCH_SIZE_EDGES, len(edges))}")

        print("\nImport completed successfully!")

    except exceptions.ServiceUnavailable as e:
        print(f"Neo4j connection error: {e}. Please ensure the database is running and accessible.")
    except Exception as e:
        print(f"An error occurred during Neo4j import: {e}")

    finally:
        driver.close()


if __name__ == "__main__":
    main()