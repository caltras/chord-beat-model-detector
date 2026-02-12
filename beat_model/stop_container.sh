#!/bin/bash

# Stop the stuck Beat-Transformer container

echo "Stopping stuck Beat-Transformer container..."

# Find and stop the container
CONTAINER_ID=$(docker ps | grep "cog-beat-transformer" | awk '{print $1}')

if [ -z "$CONTAINER_ID" ]; then
    echo "No Beat-Transformer container found running."
else
    echo "Found container: $CONTAINER_ID"
    echo "Stopping container..."
    docker stop $CONTAINER_ID
    echo "Container stopped."
    
    echo "Removing container..."
    docker rm $CONTAINER_ID
    echo "Container removed."
fi

echo "Done!"
