#!/bin/bash

### Queue
#BSUB -q c02516

### Job name
#BSUB -J testing

### GPU
#BSUB -gpu "num=1:mode=exclusive_process"

### CPU cores
#BSUB -n 4
#BSUB -R "span[hosts=1]"

### Memory
#BSUB -R "rusage[mem=40GB]"

### Maximum runtime
#BSUB -W 00:30

### Output files
#BSUB -o results/%J.out
#BSUB -e results/%J.err


# Go to project directory
cd $BLACKHOLE

cd 02456_project

# Activate virtual environment
source .venv02456/bin/activate

# Run late fusion experiment
python -m dpr_squad_embed