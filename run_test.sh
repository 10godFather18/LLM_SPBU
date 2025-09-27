#!/bin/bash

echo "Testing Llama3 model..."

if [[ ! -f "llama3_model.py" ]]; then
    echo "Error: llama3_model.py not found!"
    exit 1
fi

if [[ ! -f "test_simple.py" ]]; then
    echo "Error: test_simple.py not found!"
    exit 1
fi

python test_simple.py

if [ $? -eq 0 ]; then
    echo "Test completed successfully!"
else
    echo "Test failed!"
    exit 1
fi