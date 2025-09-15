# SMART: Scalable Multi-agent Real-time Motion Generation via Next-token Prediction

This repository is the official implementation of SMART: Scalable Multi-agent Real-time Motion Generation via Next-token Prediction. We present SMART, a novel autonomous driving motion generation paradigm that models vectorized map and agent trajectory data into discrete sequence tokens. 

## Requirements

To install requirements:

create a conda environment and install the dependencies:
```setup
conda env create -f environment.yml
conda activate SMART
pip install -r requirements.txt
```
This may take almost 15 minutes

If you encounter errors while installing pyg related dependencies, you can also execute them to complete the installation of pyg related dependencies
```setup
bash install_pyg.sh
```

Alternatively, you can configure the environment in your favorite way. Installing the latest version of [PyTorch](https://pytorch.org/), [PyG](https://pyg.org/), and [PyTorch Lightning](https://lightning.ai/pytorch-lightning/) should work well.

## Data installation

**Step 1:** Download Waymo Open Motion Dataset (we use the `scenario protocol` form dataset), and organize the data as follows: 
```
SMART
├── data
│   ├── waymo
│   │   ├── scenario
│   │   │   ├──training
│   │   │   ├──validation
│   │   │   ├──testing
├── model
├── tools
```

**Step 2:** Install the [Waymo Open Dataset API](https://github.com/waymo-research/waymo-open-dataset) as follows:

**Step 3:** Preprocess the dataset:
```
python data_preprocess.py ./data/waymo/scenario/training  ./data/waymo_processed/training
```
These two paths indicate the raw data path and the output data path. 

Then, the processed data will be saved to `data/waymo_processed/` directory as follows:
```
SMART
├── data
│   ├── waymo_processed
│   │   ├── training
│   │   ├── validation
│   │   ├──testing
├── model
├── utils
```

## Training

To train the model(s) in the paper, run this command:

```train
python train.py --config ${config_path}
```

The default config path is "configs/train/train_scalable.yaml". User need download and prepare the waymo data for training.

## Evaluation

To evaluate my model on ImageNet, run:

```eval
python eval.py --config ${config_path} --pretrain_ckpt ${ckpt_path}
```

## Pre-trained Models

To comply with the WOMD participation agreement, we will later release the model parameters of a medium model that was not trained using Waymo data. Users can then use Waymo data to fine-tune this model.

## Results

Our model achieves the following performance on :

### [Waymo Open Motion Dataset Sim Agents Challenge](https://waymo.com/open/challenges/2024/sim-agents/)

| Model name | Metirc Score |
| :--------: | ------------ |
|  SMART 8M  | 0.75         |
| SMART 36M  | 0.76         |
| SMART 96M  | 0.77         |

>📋  Include a table of results from your paper, and link back to the leaderboard for clarity and context. If your main result is a figure, include that figure and link to the command or notebook to reproduce it. 


## Visualization

![f361f8569f588d7d_log](./materials/scenario_generalization_results/complex%20traffic%20zone/f361f8569f588d7d_log.gif)

![f361f8569f588d7d_sim_0](./materials/scenario_generalization_results/complex%20traffic%20zone/f361f8569f588d7d_sim_0.gif)

![f361f8569f588d7d_sim_1](./materials/scenario_generalization_results/complex%20traffic%20zone/f361f8569f588d7d_sim_1.gif)

![f361f8569f588d7d_sim_2](./materials/scenario_generalization_results/complex%20traffic%20zone/f361f8569f588d7d_sim_2.gif)

## Todo List

 
