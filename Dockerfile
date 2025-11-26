# Use a standard Python 3.11 slim base image
FROM python:3.11-slim

# Set the working directory inside the container
WORKDIR /app

# Install system dependencies required by OpenCV for headless operation
RUN apt-get update && apt-get install -y libgl1-mesa-glx libglib2.0-0

# Copy all your project files into the container
COPY . .

# Install the Python packages from your requirements file
RUN pip install --no-cache-dir -r requirements.txt

# Expose the port the app will run on
EXPOSE 7860

# The command to run when the container starts
CMD ["python", "web_app.py"]
