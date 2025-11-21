from flask import Flask, render_template, request
import pandas as pd
import joblib
import os
from waitress import serve
import logging
import webbrowser
import threading

# Set up basic logging to see startup progress
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

logging.info("Application starting up...")

try:
    from src.planning_analyzer.analyzer import PlanningApplicationAnalyzer
    from src.timeline_predictor.predictor import TimelinePredictor
    from src.zoning_recommender.recommender import ZoningRecommender
    from src.construction_optimizer.optimizer import ConstructionOptimizer
    from src.supply_chain_predictor.predictor import SupplyChainPredictor
    logging.info("Successfully imported all source modules.")
except ImportError as e:
    logging.error(f"Error importing modules: {e}")
    exit()


app = Flask(__name__)
logging.info("Flask application initialized.")

# --- Configuration ---
MODELS_DIR = 'models'
TIMELINE_MODEL_PATH = os.path.join(MODELS_DIR, 'timeline_model.joblib')
ZONING_MODEL_PATH = os.path.join(MODELS_DIR, 'zoning_model.joblib')
SUPPLY_CHAIN_MODEL_PATH = os.path.join(MODELS_DIR, 'supply_chain_model.joblib')
SUPPLY_CHAIN_ENCODER_PATH = os.path.join(MODELS_DIR, 'supply_chain_encoder.joblib')

# --- Initialize Modules ---
logging.info("Initializing analyzer and optimizer modules...")
planning_analyzer = PlanningApplicationAnalyzer(config={})
timeline_predictor = TimelinePredictor()
zoning_recommender = ZoningRecommender(n_clusters=4)
construction_optimizer = ConstructionOptimizer()
supply_chain_predictor = SupplyChainPredictor()
logging.info("Modules initialized.")

# --- Load or Train Models ---
def load_or_train_models():
    """Loads pre-trained models or trains them if they don't exist."""
    logging.info("Checking for model files...")
    if not os.path.exists(MODELS_DIR):
        os.makedirs(MODELS_DIR)

    # Timeline Predictor
    logging.info("Loading/training Timeline Predictor model...")
    if os.path.exists(TIMELINE_MODEL_PATH):
        timeline_predictor.model = joblib.load(TIMELINE_MODEL_PATH)
    else:
        planning_data = pd.read_csv('data/planning_applications.csv')
        X_timeline, y_timeline = timeline_predictor.preprocess_data(planning_data)
        timeline_predictor.train_model(X_timeline, y_timeline)
        joblib.dump(timeline_predictor.model, TIMELINE_MODEL_PATH)
    logging.info("Timeline Predictor is ready.")

    # Zoning Recommender
    logging.info("Loading/training Zoning Recommender model...")
    if os.path.exists(ZONING_MODEL_PATH):
        zoning_recommender.model = joblib.load(ZONING_MODEL_PATH)
    else:
        zoning_data = pd.read_csv('data/zoning_data.csv')
        zoning_recommender.find_optimal_zones(zoning_data)
        joblib.dump(zoning_recommender.model, ZONING_MODEL_PATH)
    logging.info("Zoning Recommender is ready.")

    # Supply Chain Predictor
    logging.info("Loading/training Supply Chain Predictor model...")
    if os.path.exists(SUPPLY_CHAIN_MODEL_PATH) and os.path.exists(SUPPLY_CHAIN_ENCODER_PATH):
        supply_chain_predictor.model = joblib.load(SUPPLY_CHAIN_MODEL_PATH)
        supply_chain_predictor.encoder = joblib.load(SUPPLY_CHAIN_ENCODER_PATH)
    else:
        supply_data = pd.read_csv('data/supply_chain_data.csv')
        X_supply, y_supply = supply_chain_predictor.preprocess_data(supply_data)
        supply_chain_predictor.train_model(X_supply, y_supply)
        joblib.dump(supply_chain_predictor.model, SUPPLY_CHAIN_MODEL_PATH)
        joblib.dump(supply_chain_predictor.encoder, SUPPLY_CHAIN_ENCODER_PATH)
    logging.info("Supply Chain Predictor is ready.")

logging.info("Starting model loading/training process...")
load_or_train_models()
logging.info("Model loading/training process complete.")

# Must pre-load these for the web interface
logging.info("Loading data for web interface...")
try:
    clustered_zoning_data = zoning_recommender.find_optimal_zones(pd.read_csv('data/zoning_data.csv'))
    construction_tasks = pd.read_csv('data/construction_tasks.csv')
    logging.info("Web interface data loaded.")
except FileNotFoundError as e:
    logging.error(f"Could not load data for web interface: {e}. Please run scripts/generate_data.py")
    exit()


@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze_planning', methods=['POST'])
def analyze_planning():
    issues = planning_analyzer.analyze_application('data/planning_documents/non_compliant_doc.png')
    return render_template('index.html', planning_results=issues)

@app.route('/predict_timeline', methods=['POST'])
def predict_timeline_route():
    feature1 = float(request.form['feature1'])
    feature2 = float(request.form['feature2'])
    compliance_issues = int(request.form['compliance_issues'])
    
    features = {'feature1': feature1, 'feature2': feature2, 'compliance_issues': compliance_issues}
    prediction = timeline_predictor.predict_timeline(features)
    return render_template('index.html', timeline_prediction=f"{prediction:.2f} days")

@app.route('/recommend_zoning', methods=['POST'])
def recommend_zoning():
    zone_cluster = clustered_zoning_data.iloc[0]['zone_cluster']
    recommendation = zoning_recommender.recommend_land_use(zone_cluster)
    return render_template('index.html', zoning_recommendation=recommendation)

@app.route('/optimize_construction', methods=['POST'])
def optimize_construction():
    sequence = construction_optimizer.optimize_sequence(construction_tasks)
    return render_template('index.html', construction_sequence=sequence)

@app.route('/predict_supply_bottleneck', methods=['POST'])
def predict_supply_bottleneck():
    material = int(request.form['material_type'])
    volume = int(request.form['order_volume'])
    location = request.form['supplier_location']
    season = request.form['season']
    
    features = {
        'material_type': material, 
        'order_volume': volume, 
        'supplier_location': location, 
        'season': season
    }
    prediction = supply_chain_predictor.predict_bottleneck(features)
    result = "Yes" if prediction == 1 else "No"
    return render_template('index.html', supply_prediction=result)


if __name__ == '__main__':
    logging.info(f"Starting Waitress server on http://localhost:8080")
    
    # Use a timer to open the web browser automatically after a short delay
    def open_browser():
        webbrowser.open_new("http://localhost:8080")
        
    threading.Timer(1.5, open_browser).start()
    
    serve(app, host='localhost', port=8080)
