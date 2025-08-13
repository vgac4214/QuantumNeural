# ARC Quantum Neural Network Analyzer

## Overview

This application is a Streamlit-based dashboard for analyzing Quantum Neural Network models designed to solve ARC (Abstraction and Reasoning Corpus) puzzles. The application allows users to:

1. Visualize ARC puzzles
2. Analyze neural network models (with a focus on quantum neural networks)
3. View training results and performance metrics
4. Compare model metrics against reference benchmarks
5. Access documentation

The application is multilingual, supporting both French and English interfaces.

## User Preferences

Preferred communication style: Simple, everyday language.

## System Architecture

The application follows a modular architecture using Streamlit for the frontend with multiple linked pages. The codebase is organized into:

1. **Main application entry point** (`app.py`) - Sets up the main interface and handles language switching
2. **Utility modules** (in the `utils/` directory) - Provide reusable functions for data loading, visualization, model analysis, and metrics calculation
3. **Page modules** (in the `pages/` directory) - Implement different views of the application

The architecture emphasizes separation of concerns by isolating data loading, processing, visualization, and UI rendering into distinct components.

### Key Design Decisions

- **Multi-page structure**: The application uses Streamlit's multi-page feature for organization, keeping related functionality grouped together.
- **Utility modules pattern**: Common functions are extracted into utility modules for reuse across pages.
- **Translation system**: Built-in dictionary-based translation system supports multiple languages.
- **Visualization separation**: Custom visualization functions handle the rendering of complex data types.

## Key Components

### Frontend (Streamlit)

- **Main Page**: Entry point providing an overview and welcome message
- **Puzzle Visualization Page**: For viewing and exploring ARC puzzles
- **Neural Network Models Page**: For examining and analyzing model architectures
- **Training Results Page**: For viewing model training performance
- **Metrics Comparison Page**: For comparing model metrics against benchmarks
- **Documentation Page**: For accessing help and documentation

### Utility Modules

- **data_loader.py**: Functions for loading puzzles, neural network modules, and training results
- **visualization.py**: Functions for rendering puzzles, model architectures, and performance graphs
- **model_analyzer.py**: Functions for analyzing neural network structure
- **metrics.py**: Functions for loading reference metrics and calculating performance

## Data Flow

1. User selects language and navigates to a specific page
2. The page loads necessary data using functions from utility modules
3. Data is processed and transformed as needed
4. Visualizations are generated using the visualization utilities
5. Results are displayed in the Streamlit interface with appropriate translations

Data is primarily loaded from files (JSON for puzzles, markdown for results). There appears to be no database integration currently.

## External Dependencies

### Main Libraries
- **Streamlit**: For building the web interface
- **Matplotlib**: For data visualization
- **NumPy**: For numerical operations and array manipulation
- **Pandas**: For data manipulation and analysis

### Development/Deployment Tools
- **Replit**: For hosting and running the application
- **Nix**: For package management and environment configuration

## Deployment Strategy

The application is configured to run on Replit with specific deployment settings:

- **Deployment Target**: Autoscale
- **Run Command**: `streamlit run app.py --server.port 5000`
- **Server Configuration**: Headless mode, running on 0.0.0.0:5000

The application has a configured workflow that runs the Streamlit server and waits for port 5000 to be available.

## Missing Components & Future Additions

The current implementation appears to be missing:

1. **Actual model implementations**: References to quantum neural networks exist but actual model code isn't present.
2. **Training scripts**: Code for training the models isn't included.
3. **Data persistence**: No database connection is configured.
4. **Authentication system**: No user authentication is implemented.

These would be potential areas for future development.