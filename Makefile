# Makefile for the Data Cleaning Agent: shortcuts for the commands in AGENTS.md

IMAGE = data-cleaning-agent
CONTAINER = data-cleaning-agent-app

.PHONY: install run test check docker stop

install:
	@poetry install

run:
	@echo "Starting Streamlit app..."
	@poetry run streamlit run app.py

test:
	@poetry run pytest

# The two checks to run before every push
check: test
	@poetry run python scripts/check_credentials.py

# Build the image and (re)start the container in the background, with the API key from .env
docker:
	@echo "Building Docker image..."
	@docker build -t $(IMAGE) .
	@echo "Stopping existing container..."
	-@docker stop $(CONTAINER)
	@echo "Running Docker container..."
	@docker run --rm --name $(CONTAINER) -d --env-file .env -p 8501:8501 $(IMAGE)
	@echo "Open http://localhost:8501 (make stop to stop it)"

stop:
	@echo "Stopping Docker container..."
	-@docker stop $(CONTAINER)
