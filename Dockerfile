# Use an official Python runtime as a parent image
FROM python:3.10-slim

# Set the working directory in the container
WORKDIR /code

# Copy the requirements file and install dependencies
COPY ./app/main.py /code/app/main.py
COPY ./models/weather_model.pkl /code/models/weather_model.pkl

RUN pip install --no-cache-dir fastapi uvicorn scikit-learn numpy

# Expose port 8000 for FastAPI
EXPOSE 8000

# Command to run the application using uvicorn
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]