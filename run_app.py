import sys
from pathlib import Path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))
from app.gradio_app import ResearchMateApp
from src.utils.logger import log


def main():
    """ Launch ResearchMate """
    print("\n" + "="*70)
    print("🔬 ResearchMate - Multi-Agent RAG System for Academic Research")
    print("="*70 + "\n")
    
    print("Starting application...")
    print("Please wait while components initialize...\n")
    
    try:
        app = ResearchMateApp()
        
        print("Application ready!")
        print("\n" + "="*70)
        print("Access the application at:")
        print("http://localhost:7860")
        print("="*70 + "\n")
        print("Press Ctrl+C to stop the server\n")
        
        app.launch(share=False)
        
    except KeyboardInterrupt:
        print("\n\nShutting down...")
        log.info("Application stopped by user")
    
    except Exception as e:
        print(f"\n❌ Error starting application: {e}")
        log.error("Application startup failed", exception=e)
        sys.exit(1)


if __name__ == "__main__":
    main()