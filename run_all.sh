#!/bin/bash
# "facebook/esm1b_t33_650M_UR50S"
declare -a esm_models=("facebook/esm2_t6_8M_UR50D" "facebook/esm2_t12_35M_UR50D" "facebook/esm2_t36_3B_UR50D")
declare -a uniref_models=("Rostlab/prot_t5_xl_uniref50" "Rostlab/prot_t5_xl_bfd")
declare -a ankh_models=("ElnaggarLab/ankh2-ext1" "ElnaggarLab/ankh2-ext2" "ElnaggarLab/ankh2-large")
declare -a mistral_models=("RaphaelMourad/Mistral-Prot-v1-134M" "RaphaelMourad/Mistral-Prot-v1-15M" "RaphaelMourad/Mistral-Prot-v1-417M" "RaphaelMourad/Mistral-Peptide-v1-15M" "RaphaelMourad/Mistral-Peptide-v1-134M" "RaphaelMourad/Mistral-Peptide-v1-422M")
#List all folder names in the directory
datasets=($(ls -d datasets/*))
response_column="response"
random_seed=42
independent_size=0.1
test_size=0.2

for dataset in "${datasets[@]}"
do
    dataset_name=$(echo $dataset | cut -d '/' -f 2)
    input_dataset_full="$dataset/${dataset_name}.csv"
    export_path="$dataset/encoding"
    export_name="embedding_data.csv"

    mkdir -p $export_path

    # Feature extraction process
    for model in "${esm_models[@]}"
    do
        model_name=$(echo $model | cut -d '/' -f 2)
        echo "Extracting embeddings for $model"
        if [ ! -f "$export_path/$model_name/$export_name" ]; then
            python src/feature_extraction_demos/get_embedding_esm_based.py $input_dataset_full $response_column $export_path $export_name $model
        else 
            echo "Embeddings for $model already exist"
            sleep 1
        fi
    done
    for model in "${uniref_models[@]}"
    do
        model_name=$(echo $model | cut -d '/' -f 2)
        echo "Extracting embeddings for $model"
        if [ ! -f "$export_path/$model_name/$export_name" ]; then
            python src/feature_extraction_demos/get_embeddings_prot5_based.py $input_dataset_full $response_column $export_path $export_name $model
        else 
            echo "Embeddings for $model already exist"
            sleep 1
        fi
    done
    for model in "${ankh_models[@]}"
    do
        model_name=$(echo $model | cut -d '/' -f 2)
        echo "Extracting embeddings for $model"
        if [ ! -f "$export_path/$model_name/$export_name" ]; then
            python src/feature_extraction_demos/get_embedding_ankh2_based.py $input_dataset_full $response_column $export_path $export_name $model
        else 
            echo "Embeddings for $model already exist"
            sleep 1
        fi
    done
    for model in "${mistral_models[@]}"
    do
        model_name=$(echo $model | cut -d '/' -f 2)
        echo "Extracting embeddings for $model"
        if [ ! -f "$export_path/$model_name/$export_name" ]; then
            python src/feature_extraction_demos/get_embedding_mistral_based.py $input_dataset_full $response_column $export_path $export_name $model
        else 
            echo "Embeddings for $model already exist"
            sleep 1
        fi
    done

    # Visualization process
    if [ ! -d "$dataset/view_embedding" ]; then
        mkdir -p $dataset/view_embedding
    fi
    all_models=("${esm_models[@]}" "${uniref_models[@]}" "${ankh_models[@]}" "${mistral_models[@]}")

    for model in "${all_models[@]}"
    do 
        echo "Visualizing embeddings for $model"
        model_name=$(echo $model | cut -d '/' -f 2)
        if [ ! -f "$dataset/view_embedding/$model_name.png" ]; then
            python src/using_finetuned_models/view_embeddings.py $export_path/$model_name/$export_name $response_column $dataset/view_embedding/$model_name.png 
        else 
            echo "Embeddings for $model already exist"
            sleep 1
        fi
    done
    
    # Training process with embeddings
    if [ ! -d "$dataset/training_ml" ]; then
        mkdir -p $dataset/training_ml
    fi
    for model in "${all_models[@]}"
    do
        echo "Training $model"
        model_name=$(echo $model | cut -d '/' -f 2)
        if [ ! -f "$dataset/training_ml/${model_name}_exploring_${random_seed}.csv" ]; then
            python src/using_finetuned_models/training_class_model.py $export_path/$model_name/$export_name $dataset/training_ml/ $response_column $random_seed $model_name
        else 
            echo "Training for $model already exist"
            sleep 1
        fi
    done

    # Fine-tuning process
    mkdir -p $dataset/finetuned_models
    for model in "${esm_models[@]}"
    do
        echo "Fine-tuning $model ${dataset_name}"
        model_name=$(echo $model | cut -d '/' -f 2)
        if [ ! -d "$dataset/finetuned_models/$model_name" ]; then
            mkdir $dataset/finetuned_models/$model_name
        fi
        
        if [ ! -f "$dataset/finetuned_models/$model_name/performances.json" ]; then
            python src/fine_tuning/fine_tuning_esm.py $input_dataset_full $test_size $independent_size $random_seed $dataset/finetuned_models/$model_name/ $model
        else 
            echo "Fine-tuning for $model already exist"
            sleep 1
        fi
    done

    for model in "${uniref_models[@]}"
    do
       echo "Fine-tuning $model"
       model_name=$(echo $model | cut -d '/' -f 2)
    
       if [ ! -d "$dataset/finetuned_models/$model_name" ]; then
          mkdir $dataset/finetuned_models/$model_name
       fi

       if [ ! -f "$dataset/finetuned_models/$model_name/performances.json" ]; then
           python src/fine_tuning/fine_tuning_prot5.py $input_dataset_full $dataset/finetuned_models/$model_name/ $random_seed $test_size $independent_size $model
       else 
           echo "Fine-tuning for $model already exist"
       fi
    done

    for model in "${ankh_models[@]}"
    do
        echo "Fine-tuning $model ${dataset_name}"
        model_name=$(echo $model | cut -d '/' -f 2)
        if [ ! -d "$dataset/finetuned_models/$model_name" ]; then
            mkdir $dataset/finetuned_models/$model_name
        fi

        if [ ! -f "$dataset/finetuned_models/$model_name/performances.json" ]; then
            python src/fine_tuning/fine_tuning_ankh2_based.py $input_dataset_full $test_size $independent_size $random_seed $dataset/finetuned_models/$model_name/ $model
        else 
            echo "Fine-tuning for $model already exist"
            sleep 1
        fi
    done

    for model in "${mistral_models[@]}"
    do
        echo "Fine-tuning $model ${dataset_name}"
        model_name=$(echo $model | cut -d '/' -f 2)
        if [ ! -d "$dataset/finetuned_models/$model_name" ]; then
            mkdir $dataset/finetuned_models/$model_name
        fi

        if [ ! -f "$dataset/finetuned_models/$model_name/performances.json" ]; then
            python src/fine_tuning/fine_tuning_mistral_based.py $input_dataset_full $test_size $independent_size $random_seed $dataset/finetuned_models/$model_name/ $model
        else 
            echo "Fine-tuning for $model already exist"
            sleep 1
        fi
    done

    # Using fine-tuned models
    for model in "${all_models[@]}"
    do
        echo "Using fine-tuned $model $dataset_name"
        model_name=$(echo $model | cut -d '/' -f 2)
        
        # Evaluación con test.csv
        if [ ! -f "$dataset/finetuned_models/test_performances_$model_name.json" ]; then
            python src/fine_tuning/using_finetuned_model.py \
                $dataset/${dataset_name}_test.csv \
                $dataset/finetuned_models/${model_name}/finetuned_${model_name}/ \
                $response_column \
                $dataset/finetuned_models/test_performances_$model_name.json
        else
            echo "Test evaluation for $model already exists"
            sleep 1
        fi

        # Evaluación con independent.csv
        if [ ! -f "$dataset/finetuned_models/test_performances_independent_$model_name.json" ]; then
            python src/fine_tuning/using_finetuned_model.py \
                $dataset/${dataset_name}_independent.csv \
                $dataset/finetuned_models/${model_name}/finetuned_${model_name}/ \
                $response_column \
                $dataset/finetuned_models/test_performances_independent_$model_name.json
        else
            echo "Independent evaluation for $model already exists"
            sleep 1
        fi
    done

done




