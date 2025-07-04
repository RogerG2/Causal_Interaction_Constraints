
#!/bin/bash

data_path="../data/"


python main_ex1.py
python main_ex2.py
python main_ex3.py


python ../sim_astro.py --data_path $data_path
python main_astro.py --data_path $data_path

python main_idealista_NN.py --data_path $data_path
python main_idealista_trees.py --data_path $data_path

waves_data_path= "../rogue-wave-discovery-main/data/"

FG="E18"
python main_waves.py --FG $FG --data_path $waves_data_path

FG="DAG_ICM"
python main_waves.py --FG $FG --data_path $waves_data_path

FG="UNCONSTRAINED"
python main_waves.py --FG $FG --data_path $waves_data_path

FG="UNCONSTRAINED_DAG_ICM"
python main_waves.py --FG $FG --data_path $waves_data_path

