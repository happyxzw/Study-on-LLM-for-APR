#!/bin/bash
timenow=$(date +%Y%m%d_%H%M%S)
PROJECT_ROOT=$(cd "$(dirname "$0")/.." && pwd)
models_dir="$PROJECT_ROOT/models"
model_type="gpt-4o" #CodeLlama-Instruct-7b;deepseekcoder-6.7b
enhance_methods="rag" #zero-shot;few-shot;rag;cot


JDK8="$PROJECT_ROOT/jdk-8"
JDK11="$PROJECT_ROOT/jdk-11"
use_java8() {
        export JAVA_HOME="$JDK8"
        export PATH="$JAVA_HOME/bin:$ORIGINAL_PATH"
    }
use_java11() {
        export JAVA_HOME="$JDK11"
        export PATH="$JAVA_HOME/bin:$ORIGINAL_PATH"
    }
ORIGINAL_PATH="$PATH"

seeds=(42 123 2026)
benchmark_names=("quixbugs-java_c1" "humaneval_c1" "defects4j_c1")
for seed in "${seeds[@]}"; do
    echo "Starting generating output for seed $seed =========="
    for benchmark_name in "${benchmark_names[@]}"; do
        base_name=$(echo $benchmark_name | sed 's/_c[12]$//')
        config=$(echo $benchmark_name | grep -o '_c[12]$' | sed 's/_//')
        output_dir="$PROJECT_ROOT/datasets/results/$base_name/$model_type/$enhance_methods/seed_$seed/"
        output_file_name="${model_type}_${enhance_methods}_on_${benchmark_name}_output.json"
        mkdir -p "$output_dir"
        if [[ "$enhance_methods" == "rag" || "$enhance_methods" == "cot" ]]; then
            python src/rag.py \
            --benchmark_data "$PROJECT_ROOT/datasets/benchmarks/$benchmark_name.json" \
            --benchmark_name $benchmark_name \
            --select TopK \
            --n_example 2 \
            --num_output 10 \
            --gen_chunk 6 \
            --seed $seed \
            --enhance_methods "$enhance_methods" \
            --model_type "$model_type" \
            --model_name_or_path "$models_dir/$model_type" \
            --output_dir "$output_dir" \
            --output_file_name "$output_file_name"
        else
            python "$PROJECT_ROOT/src/generate_patch.py" \
            --output_file_name $output_file_name \
            --benchmark_data "$PROJECT_ROOT/datasets/benchmarks/$benchmark_name.json" \
            --benchmark_name $benchmark_name \
            --output_dir "$output_dir" \
            --model_type "$model_type" \
            --model_name_or_path "$models_dir/$model_type" \
            --enhance_methods "$enhance_methods" \
            --num_output 10 \
            --max_new_tokens 512 \
            --max_seq_len 1024 \
            --use_bug_type False \
            --seed $seed \
            --generation_batch_size 10
        fi 
    done

# #     # benchmark_names=("humaneval_c1" ) 
    base_tmp_dir="$PROJECT_ROOT/datasets/tmp_benchmark"
    echo "Start validation..."
    mkdir -p $base_tmp_dir 
    for benchmark_name in "${benchmark_names[@]}"; do
        base_name=$(echo $benchmark_name | sed 's/_c[12]$//')
        config=$(echo $benchmark_name | grep -o '_c[12]$' | sed 's/_//')
        output_dir="$PROJECT_ROOT/datasets/results/$base_name/$model_type/$enhance_methods/seed_$seed/"
        output_file_name="${model_type}_${enhance_methods}_on_${benchmark_name}_output.json"
        validation_file_name="${model_type}_${enhance_methods}_on_${benchmark_name}_valid.json"
        if [[ "$base_name" == *"humaneval"* ]]; then
            use_java8
            benchmark_dir="$PROJECT_ROOT/datasets/humaneval-java/"
            tmp_dir=$benchmark_name'_'$timenow
            cp -r $benchmark_dir $base_tmp_dir'/'$tmp_dir'/'
            python src/patch_validation.py \
            --input_file  $output_dir$output_file_name  \
            --output_dir $output_dir \
            --benchmark_dir $base_tmp_dir'/'$tmp_dir'/' \
            --benchmark_name $base_name \
            --enhance_methods $enhance_methods \
            --model_type $model_type \
            --train_dataset $train_dataset \
            --validation_file $output_dir$validation_file_name \
            --log_file $output_dir${model_type}_${enhance_methods}_on_${benchmark_name}_validation.log
            rm -rf $base_tmp_dir'/'$tmp_dir'/'
        elif [[ "$base_name" == *"quixbugs-java"* ]]; then
            use_java8
            benchmark_dir="$PROJECT_ROOT/datasets/quixbugs/"
            tmp_dir=$benchmark_name'_'$timenow
            cp -r $benchmark_dir $base_tmp_dir'/'$tmp_dir
            python src/patch_validation.py \
            --input_file  $output_dir$output_file_name  \
            --output_dir $output_dir \
            --benchmark_dir $base_tmp_dir'/'$tmp_dir \
            --benchmark_name $base_name \
            --enhance_methods $enhance_methods \
            --model_type $model_type \
            --train_dataset $train_dataset \
            --validation_file $output_dir$validation_file_name \
            --log_file $output_dir${model_type}_${enhance_methods}_on_${benchmark_name}_validation.log
            rm -rf $base_tmp_dir'/'$tmp_dir
        elif [ "$base_name" = "defects4j" ]; then
            use_java11
            benchmark_dir="$PROJECT_ROOT/datasets/defects4j/"
            tmp_dir=$benchmark_name'_'$timenow
            cp -r $benchmark_dir $base_tmp_dir'/'$tmp_dir
            python src/patch_validation.py \
            --input_file  $output_dir$output_file_name  \
            --output_dir $output_dir \
            --benchmark_dir $base_tmp_dir'/'$tmp_dir'/' \
            --benchmark_name $base_name \
            --enhance_methods $enhance_methods \
            --model_type $model_type \
            --validation_time '_'$timenow \
            --validation_file $output_dir$validation_file_name \
            --log_file $output_dir${model_type}_${enhance_methods}_on_${benchmark_name}_validation.log
            rm -rf $base_tmp_dir'/'$tmp_dir'/'
        else
            echo "Wrong benchmark name!"
        fi
    done

    # Diff extraction runs right after validation, while the cleaned outputs
    # are fresh.  It reads the *_output_cleaned.json the validator just wrote
    # and emits *_with_diffs.json beside it.  --judge additionally runs the
    # paid fault-type judge and backfills the result; drop the flag for a free, CPU-only pass.

    # echo "Start diff extraction (seed $seed)..."
    # for benchmark_name in "${benchmark_names[@]}"; do
    #     base_name=$(echo $benchmark_name | sed 's/_c[12]$//')
    #     output_dir="$PROJECT_ROOT/datasets/results/$base_name/$model_type/$enhance_methods/seed_$seed/"
    #     cleaned_file="${output_dir}${model_type}_${enhance_methods}_on_${benchmark_name}_output_cleaned.json"
    #     if [ -f "$cleaned_file" ]; then
    #         echo "  extracting: $benchmark_name"
    #         python src/extract_diffs.py "$cleaned_file" \
    #             || echo "  diff extraction failed: $cleaned_file"
    #     else
    #         echo "  skip (no cleaned output, validation likely failed): $cleaned_file"
    #     fi
    # done
# done
    echo "Starting analysis..."
    benchmark_names=( "quixbugs-java_c1" "humaneval_c1" "defects4j_c1")
    for benchmark_name in "${benchmark_names[@]}"; do
            base_name=$(echo $benchmark_name | sed 's/_c[12]$//')
            config=$(echo $benchmark_name | grep -o '_c[12]$' | sed 's/_//')
            output_dir="$PROJECT_ROOT/datasets/results/$base_name/$model_type/$enhance_methods/"
            validation_file="${output_dir}${model_type}_${enhance_methods}_on_${benchmark_name}_valid.json"
            echo "Analysing $benchmark_name ..."
            python src/analyse_benchmark.py \
            "$output_dir" \
            "$base_name" \
            "$model_type" \
            "datasets/benchmarks/$benchmark_name.json"
    done