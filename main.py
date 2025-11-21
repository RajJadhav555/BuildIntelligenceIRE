from src.planning_analyzer.analyzer import PlanningApplicationAnalyzer
from src.timeline_predictor.predictor import TimelinePredictor
from src.zoning_recommender.recommender import ZoningRecommender
from src.construction_optimizer.optimizer import ConstructionOptimizer
from src.supply_chain_predictor.predictor import SupplyChainPredictor

def main():
    """
    Main function to run the BuildIntelligence Ireland application.
    """
    print("Initializing BuildIntelligence Ireland System...")

    # Initialize all modules
    planning_analyzer = PlanningApplicationAnalyzer(config={})
    timeline_predictor = TimelinePredictor()
    zoning_recommender = ZoningRecommender()
    construction_optimizer = ConstructionOptimizer()
    supply_chain_predictor = SupplyChainPredictor()

    print("All modules initialized.")

    # This main function will be expanded to create a command-line interface
    # or to launch a web server for interacting with the system.
    # For now, it serves as a central point for the project.

    print("BuildIntelligence Ireland system is ready.")


if __name__ == '__main__':
    main()
