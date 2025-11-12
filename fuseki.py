from SPARQLWrapper import SPARQLWrapper, JSON, POST, DIGEST, BASIC
import random
from rdflib import Graph, Namespace, URIRef, Literal, RDF, XSD
from datetime import datetime

class FusekiClient:
    n_observations = 0
    def __init__(self, endpoint_url, dataset_name, username=None, password=None):
        """
        Initialiser le client Fuseki
        Args:
            endpoint_url: URL du serveur Fuseki (ex: http://localhost:3030)
            dataset_name: Nom du dataset
            username: Nom d'utilisateur (optionnel)
            password: Mot de passe (optionnel)
        """
        self.query_endpoint = f"{endpoint_url}/{dataset_name}/query"
        self.update_endpoint = f"{endpoint_url}/{dataset_name}/update"
        self.data_endpoint = f"{endpoint_url}/{dataset_name}/data"
        self.username = username
        self.password = password

    def _setup_sparql(self, endpoint, auth_type=BASIC):
        """Configure SPARQLWrapper avec authentification si nécessaire"""
        sparql = SPARQLWrapper(endpoint)
        
        if self.username and self.password:
            sparql.setHTTPAuth(auth_type)
            sparql.setCredentials(self.username, self.password)
        
        return sparql

    def query(self, sparql_query):
        """Exécuter une requête SELECT"""
        sparql = self._setup_sparql(self.query_endpoint)
        sparql.setQuery(sparql_query)
        sparql.setReturnFormat(JSON)
        
        try:
            results = sparql.query().convert()
            return results
        except Exception as e:
            print(f"Erreur lors de la requête: {e}")
            return None

    def update(self, sparql_update):
        """Exécuter une requête UPDATE (INSERT, DELETE)"""
        # Try BASIC auth first
        sparql = self._setup_sparql(self.update_endpoint, auth_type=BASIC)
        sparql.setQuery(sparql_update)
        sparql.setMethod(POST)
        
        try:
            sparql.query()
            return True
        except Exception as e:
            print(f"Erreur avec Basic Auth: {e}")
            
            # Try DIGEST auth if BASIC fails
            try:
                print("Tentative avec Digest Auth...")
                sparql = self._setup_sparql(self.update_endpoint, auth_type=DIGEST)
                sparql.setQuery(sparql_update)
                sparql.setMethod(POST)
                sparql.query()
                return True
            except Exception as e2:
                print(f"Erreur avec Digest Auth: {e2}")
                return False

    def upload_data(self, data: str, data_format: str = "text/turtle") -> bool:
        """Upload RDF data using SPARQL UPDATE"""
        try:
            # Parse the Turtle data and convert to SPARQL INSERT
            lines = data.strip().split('\n')
            prefixes = []
            triples = []
            
            for line in lines:
                line = line.strip()
                if line.startswith('@prefix'):
                    # Convert Turtle prefix to SPARQL prefix
                    prefixes.append(line.replace('@prefix', 'PREFIX').replace(' .', ''))
                elif line and not line.startswith('#'):
                    triples.append(line)
            
            # Build SPARQL UPDATE query
            update_query = '\n'.join(prefixes) + '\n\nINSERT DATA {\n' + '\n'.join(triples) + '\n}'
            
            print("SPARQL UPDATE Query:")
            print(update_query[:500])  # Print first 500 chars
            print("\n")
            
            # Use the update method
            success = self.update(update_query)
            if success:
                print("Data uploaded successfully via UPDATE")
            return success
            
        except Exception as e:
            print(f"Error uploading data: {e}")
            import traceback
            traceback.print_exc()
            return False

    @staticmethod
    def detections_to_rdf(detections, url="", dataset_uri="http://example.org/detection/"):
        """
        Convert YOLO detections to RDF aligned with detection ontology.
        Each image becomes an Observation; each detected object is typed
        according to its YOLO class (e.g., :person, :car, etc.).
        """
        FusekiClient.n_observations += 1
        g = Graph()
        DET = Namespace(dataset_uri)

        # Generate timestamp automatically
        timestamp = datetime.utcnow().isoformat()

        # Create Observation individual
        obs_id = timestamp.replace(":", "_").replace(".", "_")
        obs_uri = URIRef(f"{dataset_uri}observation_{obs_id}")
        g.add((obs_uri, RDF.type, DET.Observation))
        g.add((obs_uri, DET.timestamp, Literal(timestamp, datatype=XSD.dateTime)))
        g.add((obs_uri, DET.url, Literal(url)))

        # Create Object individuals linked to this Observation
        for i, det in enumerate(detections):
            class_name = det["class_name"].strip().replace(" ", "_")
            obj_uri = URIRef(f"{dataset_uri}object_{i}")

            # Object is an instance of its semantic class
            class_uri = URIRef(f"{dataset_uri}{class_name}")

            g.add((obj_uri, RDF.type, class_uri))
            g.add((obj_uri, DET.class_name, Literal(class_name)))
            g.add((obj_uri, DET.x_start, Literal(det["bounding_box"]["x1"], datatype=XSD.float)))
            g.add((obj_uri, DET.y_start, Literal(det["bounding_box"]["y1"], datatype=XSD.float)))

            # Link Observation → Object
            g.add((obs_uri, DET.contains, obj_uri))

        return g.serialize(format="turtle")