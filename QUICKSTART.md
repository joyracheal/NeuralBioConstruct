Set up
# create conda env (if using conda)
conda env create -f environment.yml
conda activate NeuralBioConstruct

# or using pip
pip install -r requirements.txt

Open terminal and run:
python -c "from models.neural_optimizer import *; print('module ready')"
# Or run your train script (example)
python train.py --config configs/train_config.yaml
