#!/bin/bash

data_path="../data/"
tag="paper"


python main_ex1.py --n_reps 200 --tag $tag
python main_ex2.py
python main_ex3.py --n_reps 100 --tag $tag


python ../sim_astro.py --data_path $data_path
python main_astro.py --data_path $data_path

python main_idealista_NN.py --data_path $data_path/idealista/ --n_reps 500 --tag $tag
python main_idealista_trees.py --data_path $data_path/idealista/ --n_reps 500 --tag $tag

waves_data_path="$data_path/rogue_waves/"

for seed in 0 1 2; do
    for FG in E18 DAG_ICM UNCONSTRAINED UNCONSTRAINED_DAG_ICM; do
        python main_waves.py --FG $FG --seed $seed --data_path $waves_data_path --tag $tag
    done
done

python analysis.py --tag $tag
