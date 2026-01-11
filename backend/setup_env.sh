#!/bin/bash
# Setup script for the preprocessing pipeline

echo "Setting up environment..."

# Create .env file if it doesn't exist
if [ ! -f .env ]; then
    if [ -f env.example ]; then
        echo "Creating .env file from env.example..."
        cp env.example .env
        echo "Please edit .env with your configuration"
    elif [ -f .env.example ]; then
        echo "Creating .env file from .env.example..."
        cp .env.example .env
        echo "Please edit .env with your configuration"
    else
        echo "Warning: No env.example or .env.example found"
    fi
fi

# Create data directory
mkdir -p data

# Create sample_data directory
mkdir -p sample_data

echo "Setup complete!"
echo "Next steps:"
echo "1. Edit .env with your MongoDB URI and API keys"
echo "2. Install dependencies: pip install -r requirements.txt"
echo "3. Run demo: python -m app.run_demo"

