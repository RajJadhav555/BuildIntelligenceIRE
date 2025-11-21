# Dockerfile for BuildIntelligence Ireland

# Start with a Python 3.11 base image
FROM python:3.11-slim

# Set the working directory in the container
WORKDIR /app

# Copy the requirements file into the container
COPY requirements.txt .

# Install Tesseract OCR
RUN apt-get update && apt-get install -y tesseract-ocr

# Install the Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy the rest of the application code into the container
COPY . .

# Generate the synthetic data (can be commented out if data is pre-packaged)
RUN python scripts/generate_data.py

# Expose the port the app runs on
EXPOSE 8080

# The command to run the application
CMD ["waitress-serve", "--host=0.0.0.0", "--port=8080", "app:app"]
