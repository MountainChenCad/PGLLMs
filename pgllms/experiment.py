"""
PG-LLMs: Physics-Guided Large Language Models for Radar HRRP Target Classification.

The LLM is used as a few-shot classifier with LISTA-extracted scattering centers
and physics-informed Chain-of-Thought prompting (span, shift invariance, amplitude topology).

Usage:
    python pgllms/experiment.py \
      --model_name deepseek-chat --api_key KEY --api_provider deepseek_platform \
      --dataset_key simulated --sc_method lista --cot_mode physics \
      --n_way 3 --k_shot_support 1 --num_fsl_tasks 50

    # With dynamic neighbors:
    python pgllms/experiment.py ... --use_dynamic_neighbors --similarity_metric euclidean_on_sc
"""

import sys
import importlib

# Fix for Python 3.8 and google-api-core/importlib_metadata issue
if sys.version_info < (3, 10):
    try:
        import importlib_metadata
        import importlib.metadata
        if not hasattr(importlib.metadata, 'packages_distributions'):
            importlib.metadata.packages_distributions = importlib_metadata.packages_distributions
    except ImportError:
        pass

import os
import re
import numpy as np
import argparse
import csv
import pickle
from datetime import datetime
from collections import Counter
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from tqdm import tqdm

_current_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(_current_dir)
if _project_root not in sys.path:
    sys.path.insert(0, _project_root)

from configs import (
    DEFAULT_DATASET_KEY, AVAILABLE_DATASETS,
    PREPROCESS_MAT_TO_NPY, PROCESSED_DATA_DIR, TEST_SPLIT_SIZE, RANDOM_STATE,
    get_dataset_config,
    SCATTERING_CENTER_EXTRACTION as DEFAULT_SC_EXTRACTION_CONFIG,
    SCATTERING_CENTER_ENCODING as DEFAULT_SC_ENCODING_CONFIG,
    DEFAULT_FSL_TASK_SETUP, DEFAULT_LLM_CALLER_PARAMS,
    DEFAULT_NUM_CONSISTENCY_PATHS, DEFAULT_CONSISTENCY_TEMPERATURE,
    RESULTS_BASE_DIR, DEFAULT_LIMIT_TEST_SAMPLES,
)

from pgllms.data import (
    prepare_npy_data_and_scattering_centers,
    load_processed_data,
    build_fsl_tasks,
)
from pgllms.api import OpenAICaller, AnthropicCaller, GoogleCaller
from pgllms.prompt import PromptConstructorSC, select_k_most_similar_from_support_pool

DEFAULT_SC_METHOD = "lista"
DEFAULT_COT_MODE = "physics"


# ---- Utility functions ----

def parse_llm_output_for_label(llm_response_text, class_names, open_ended_match=False):
    if not llm_response_text:
        return None

    if open_ended_match:
        processed_response_early = llm_response_text.lower().strip()
        lead_ins = ["the predicted target class is", "predicted target class:",
                     "my prediction is", "the target is", "i believe the target is"]
        for lead_in in lead_ins:
            if processed_response_early.startswith(lead_in):
                processed_response_early = processed_response_early[len(lead_in):].strip()

        sorted_class_names_early = sorted(class_names, key=len, reverse=True)
        for cn_early in sorted_class_names_early:
            if re.search(r'\b' + re.escape(cn_early.lower()) + r'\b', processed_response_early):
                return cn_early
            if cn_early.lower() in processed_response_early:
                if len(cn_early) > 3 or processed_response_early.index(cn_early.lower()) == 0:
                    return cn_early

    match = re.search(r"Predicted Target Class:\s*([^\n`]+)`?", llm_response_text, re.IGNORECASE)
    if match:
        extracted_name = match.group(1).strip().rstrip('.')
        for cn in class_names:
            if cn.lower() == extracted_name.lower():
                return cn

    processed_response = llm_response_text.lower()
    # Strip punctuation (including CJK punctuation via unicode escapes) before matching
    chars_to_remove = ['.', ',', ':', '"', '\'', '\uff1a', '`', '[', ']', '\u300e', '\u300f', '\u3010', '\u3011', '(', ')', '\uff08', '\uff09', '*']
    for char_to_remove in chars_to_remove:
        processed_response = processed_response.replace(char_to_remove, "")

    sorted_class_names = sorted(class_names, key=len, reverse=True)
    for cn in sorted_class_names:
        processed_cn = cn.lower()
        for char_to_remove in chars_to_remove:
            processed_cn = processed_cn.replace(char_to_remove, "")
        if not processed_cn:
            continue
        if not open_ended_match and re.search(r'\b' + re.escape(processed_cn) + r'\b', processed_response):
            return cn
        if processed_cn in processed_response:
            return cn

    return None


def get_api_caller(provider_name, model_name, api_key, base_url, google_api_endpoint, llm_params):
    common_params = {"model_name": model_name, "api_key": api_key, **llm_params}
    if provider_name.lower() in ["openai", "deepseek_platform", "zhipuai_glm"]:
        return OpenAICaller(base_url=base_url, **common_params)
    elif provider_name.lower() == "anthropic":
        return AnthropicCaller(base_url=base_url, **common_params)
    elif provider_name.lower() == "google":
        return GoogleCaller(google_api_endpoint=google_api_endpoint, **common_params)
    else:
        raise ValueError(f"Unsupported API provider: {provider_name}")


def calculate_confidence_interval_95(metric_values):
    metric_values = np.array(metric_values, dtype=float)
    n = len(metric_values)
    if n == 0:
        return {'mean': 0.0, 'margin': 0.0, 'ci_lower': 0.0, 'ci_upper': 0.0}
    mean = np.mean(metric_values)
    std_error = np.sqrt(mean * (1 - mean) / n)
    z_critical = 1.96
    margin = z_critical * std_error
    ci_lower = max(0.0, mean - margin)
    ci_upper = min(1.0, mean + margin)
    return {'mean': mean, 'margin': margin, 'ci_lower': ci_lower, 'ci_upper': ci_upper}


def calculate_f1_confidence_interval_95(y_true, y_pred, n_bootstrap=1000, random_state=42):
    np.random.seed(random_state)
    original_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    bootstrap_f1_scores = []
    n_samples = len(y_true)
    for _ in range(n_bootstrap):
        indices = np.random.choice(n_samples, size=n_samples, replace=True)
        y_true_boot = y_true[indices]
        y_pred_boot = y_pred[indices]
        try:
            f1_boot = f1_score(y_true_boot, y_pred_boot, average='macro',
                               labels=np.unique(np.concatenate([y_true, y_pred])), zero_division=0)
            bootstrap_f1_scores.append(f1_boot)
        except Exception:
            bootstrap_f1_scores.append(original_f1)
    bootstrap_f1_scores = np.array(bootstrap_f1_scores)
    ci_lower = np.percentile(bootstrap_f1_scores, 2.5)
    ci_upper = np.percentile(bootstrap_f1_scores, 97.5)
    margin = (ci_upper - ci_lower) / 2.0
    return {'mean': original_f1, 'margin': margin, 'ci_lower': ci_lower, 'ci_upper': ci_upper}


def draw_confusion_matrix(label_true, label_pred, label_name, title="Confusion Matrix",
                           pdf_save_path=None, dpi=150):
    cm = confusion_matrix(y_true=label_true, y_pred=label_pred, normalize='true')
    n_classes_cm = cm.shape[0]
    n_classes_label = len(label_name)
    if n_classes_cm != n_classes_label:
        print(f"Label count ({n_classes_label}) != confusion matrix dim ({n_classes_cm})")
        label_name = label_name[:n_classes_cm]
        n_classes = n_classes_cm
    else:
        n_classes = n_classes_cm

    norm = plt.Normalize(vmin=0, vmax=1)
    fig_size = (n_classes * 1.1, n_classes * 1.1)
    plt.figure(figsize=fig_size, facecolor='white')
    ax = plt.gca()
    for i in range(n_classes):
        for j in range(n_classes):
            rect = plt.Rectangle((j - 0.5, i - 0.5), 1, 1, linewidth=1.5,
                                 edgecolor='black', facecolor='none')
            ax.add_patch(rect)
            color = plt.cm.Blues(norm(cm[i, j]))
            rect_fill = plt.Rectangle((j - 0.5, i - 0.5), 1, 1, linewidth=0, facecolor=color)
            ax.add_patch(rect_fill)
            text_color = 'white' if cm[i, j] > 0.5 else 'black'
            plt.text(j, i, f"{cm[i, j]:.2f}", ha='center', va='center',
                     fontsize=8, color=text_color)
    ax.set_xticks(range(n_classes))
    ax.set_yticks(range(n_classes))
    ax.set_xticklabels(label_name, rotation=60, ha='right', fontsize=9)
    ax.set_yticklabels(label_name, fontsize=9)
    ax.set_xlabel("Predicted Label", fontsize=11, labelpad=15)
    ax.set_ylabel("True Label", fontsize=11, labelpad=15)
    ax.set_title(title, fontsize=12, pad=20)
    ax.set_aspect('equal', adjustable='box')
    ax.tick_params(axis='both', length=0)
    plt.xlim(-0.5, n_classes - 0.5)
    plt.ylim(n_classes - 0.5, -0.5)
    plt.tight_layout()
    plt.subplots_adjust(left=0.15, right=0.95, top=0.9, bottom=0.2)
    if pdf_save_path:
        plt.savefig(pdf_save_path, bbox_inches='tight', dpi=dpi, facecolor='white')
        print(f"Confusion matrix saved to: {pdf_save_path}")
    plt.close()


def run_fsl_experiment_main(current_config):
    """Run FSL LLM experiment with full ablation support."""
    dataset_key = current_config.dataset_key
    fsl_cfg = current_config.fsl_setup

    print(
        f"\n{'=' * 60}\n"
        f"PG-LLMs | Dataset: {dataset_key} | "
        f"Model: {current_config.model_name} ({current_config.api_provider})\n"
        f"FSL: {fsl_cfg['n_way']}W-{fsl_cfg['k_shot_support']}K-{fsl_cfg['q_shot_query']}Q, Tasks: {fsl_cfg['num_fsl_tasks']}\n"
        f"SC Method: {current_config.sc_extraction_config.get('method', 'N/A')} | "
        f"CoT Mode: {getattr(current_config, 'cot_mode', 'physics')} | "
        f"Dynamic Neighbors: {getattr(current_config, 'use_dynamic_neighbors', False)}\n"
        f"Consistency: {current_config.num_consistency_paths} paths | "
        f"Prompt Ablations: Sys={current_config.prompt_include_system_instruction} "
        f"Bg={current_config.prompt_include_background_knowledge} "
        f"Cand={current_config.prompt_include_candidate_list} "
        f"Fmt={current_config.prompt_include_output_format}\n"
        f"Tag: {current_config.experiment_tag}\n{'=' * 60}"
    )

    # Load data
    load_result = load_processed_data(dataset_key, current_config, load_scattering_centers=True)
    if load_result[0] is None and load_result[2] is None:
        print(f"Dataset '{dataset_key}' failed to load. Skipping.")
        return {}

    _, _, X_meta_test_hrrp, y_meta_test_original, \
        _, X_meta_test_sc_list, label_encoder, class_names_all_dataset = load_result

    # Load test filenames
    processed_path = os.path.join(current_config.PROCESSED_DATA_DIR, "fsl_data",
                                   f"{dataset_key}{'_snr' + str(current_config.snr_db) if current_config.snr_db is not None else ''}")
    test_filenames_pkl = os.path.join(processed_path, "test_filenames.pkl")
    if os.path.exists(test_filenames_pkl):
        with open(test_filenames_pkl, 'rb') as f:
            test_data = pickle.load(f)
        if isinstance(test_data, dict):
            meta_test_filenames = test_data['test_filenames']
        else:
            meta_test_filenames = test_data
    else:
        meta_test_filenames = [f"sample_{i}" for i in range(len(X_meta_test_hrrp))]

    if not current_config.sc_extraction_config["enabled"]:
        print("SC extraction disabled. Skipping.")
        return {}

    if X_meta_test_hrrp is None or X_meta_test_hrrp.size == 0:
        print("Meta-test data empty. Skipping.")
        return {}

    # Limit test samples
    data_pool_hrrp = X_meta_test_hrrp
    data_pool_original_labels = y_meta_test_original
    data_pool_sc_list = X_meta_test_sc_list
    data_pool_filenames = meta_test_filenames

    if current_config.limit_test_samples is not None and current_config.limit_test_samples > 0:
        num_available = len(X_meta_test_hrrp)
        num_to_sample = min(current_config.limit_test_samples, num_available)
        np.random.seed(current_config.RANDOM_STATE)
        indices = np.random.choice(np.arange(num_available), num_to_sample, replace=False)
        data_pool_hrrp = X_meta_test_hrrp[indices]
        data_pool_original_labels = y_meta_test_original[indices]
        data_pool_sc_list = [X_meta_test_sc_list[i] for i in indices] if X_meta_test_sc_list else None
        data_pool_filenames = [meta_test_filenames[i] for i in indices]
        print(f"Sampled data pool: {len(data_pool_hrrp)}")

    # Build FSL tasks
    fsl_config_for_build = {**current_config.fsl_setup}

    fsl_tasks = build_fsl_tasks(
        data_pool_hrrp, data_pool_original_labels, data_pool_sc_list,
        label_encoder, fsl_config_for_build,
        current_config.sc_encoding_config,
        current_config.sc_extraction_config,
        current_config.RANDOM_STATE,
        data_pool_filenames=data_pool_filenames,
    )

    if not fsl_tasks:
        print("Failed to build FSL tasks. Skipping.")
        return {}

    # Setup LLM caller
    effective_temperature = current_config.consistency_temperature \
        if current_config.num_consistency_paths > 1 \
        else current_config.llm_caller_params["temperature"]
    current_run_llm_params = {**current_config.llm_caller_params, "temperature": effective_temperature}

    llm_api_caller = get_api_caller(
        current_config.api_provider, current_config.model_name, current_config.api_key,
        current_config.base_url, current_config.google_api_endpoint,
        current_run_llm_params
    )

    # Results directory
    model_name_sanitized = current_config.model_name.replace("/", "_").replace(".", "_").replace(":", "-")
    exp_name_parts = [
        "FSL_SC", dataset_key, model_name_sanitized,
        f"{fsl_cfg['n_way']}W", f"{fsl_cfg['k_shot_support']}K",
        f"{fsl_cfg['q_shot_query']}Q", f"{len(fsl_tasks)}tasks"
    ]
    if current_config.experiment_tag:
        exp_name_parts.append(current_config.experiment_tag)
    exp_folder_name = "_".join(exp_name_parts)

    specific_run_results_dir = os.path.join(
        current_config.RESULTS_BASE_DIR, dataset_key, model_name_sanitized,
        current_config.experiment_tag if current_config.experiment_tag else "default_run",
        exp_folder_name
    )
    os.makedirs(specific_run_results_dir, exist_ok=True)

    prompts_responses_dir = os.path.join(specific_run_results_dir, "prompts_and_responses")
    os.makedirs(prompts_responses_dir, exist_ok=True)

    # Dynamic neighbor settings
    use_dynamic_neighbors = getattr(current_config, 'use_dynamic_neighbors', False)
    similarity_metric = getattr(current_config, 'similarity_metric', 'euclidean_on_sc')

    task_start_idx = current_config.fsl_setup.get("task_start_idx", 0)
    tasks_to_run = fsl_tasks[task_start_idx:]
    print(f"\nStarting LLM predictions for {len(tasks_to_run)} FSL tasks (offset={task_start_idx})...")

    all_query_true_labels_original = []
    all_query_pred_llm_original_labels = []
    total_llm_calls = 0

    for task_idx, task_data in enumerate(
            tqdm(tasks_to_run, desc=f"FSL ({model_name_sanitized})", leave=False, unit="task"),
            start=task_start_idx):
        task_specific_class_names = list(task_data["task_classes"])

        cot_mode = getattr(current_config, 'cot_mode', 'physics')
        prompt_constructor = PromptConstructorSC(
            dataset_key, task_specific_class_names,
            current_config.sc_encoding_config,
            include_system_instruction=current_config.prompt_include_system_instruction,
            include_background_knowledge=current_config.prompt_include_background_knowledge,
            include_candidate_list=current_config.prompt_include_candidate_list,
            include_output_format_instruction=current_config.prompt_include_output_format,
            cot_mode=cot_mode,
        )

        # Build few-shot examples (with optional dynamic neighbor selection)
        few_shot_examples_for_prompt = []
        if fsl_cfg["k_shot_support"] > 0:
            if use_dynamic_neighbors:
                # Dynamic neighbor selection per query
                for class_idx in range(len(task_data["support_labels"])):
                    class_label = task_data["support_labels"][class_idx]
                    class_sc_texts = task_data["support_sc_texts"][class_idx]
                    for sc_text in class_sc_texts:
                        few_shot_examples_for_prompt.append((sc_text, class_label))

                # Will be re-selected per query below
                base_examples = few_shot_examples_for_prompt.copy()
            else:
                # Standard: use all support examples
                for class_idx in range(len(task_data["support_labels"])):
                    class_label = task_data["support_labels"][class_idx]
                    class_sc_texts = task_data["support_sc_texts"][class_idx]
                    for sc_text in class_sc_texts:
                        few_shot_examples_for_prompt.append((sc_text, class_label))

        task_query_sc_texts = task_data["query_sc_texts"]
        task_query_labels = task_data["query_labels"]
        task_query_filenames = task_data.get("query_filenames",
                                             [f"task{task_idx}_q{i}" for i in range(len(task_query_sc_texts))])

        for query_idx_in_task, query_sc_text_for_prompt in enumerate(task_query_sc_texts):
            if use_dynamic_neighbors and fsl_cfg["k_shot_support"] > 0:
                # Re-select neighbors dynamically for this query
                query_hrrp = task_data["query_hrrp"][query_idx_in_task] \
                    if similarity_metric in ["dtw_on_hrrp", "euclidean_on_hrrp"] else None
                query_sc_list = task_data["query_sc_list"][query_idx_in_task] \
                    if similarity_metric == "euclidean_on_sc" else None

                few_shot_examples_for_prompt = select_k_most_similar_from_support_pool(
                    query_hrrp_if_needed=query_hrrp,
                    query_sc_list_if_needed=query_sc_list,
                    support_pool_hrrps=task_data["support_hrrp_actual"],
                    support_pool_sc_lists=task_data["support_sc_list_actual"],
                    support_pool_labels_original=task_data["support_labels_actual"],
                    support_pool_sc_texts_for_prompt=[
                        text for texts in task_data["support_sc_texts"] for text in texts
                    ],
                    total_k_shots_for_prompt=fsl_cfg["n_way"] * fsl_cfg["k_shot_support"],
                    similarity_metric=similarity_metric,
                    sc_extraction_config=current_config.sc_extraction_config,
                    sc_feature_type_for_similarity="pos_amp_flat",
                    dataset_key=dataset_key,
                )

            prompt_str = prompt_constructor.construct_prompt_with_sc(
                query_sc_text_for_prompt, few_shot_examples_for_prompt
            )
            all_query_true_labels_original.append(task_query_labels[query_idx_in_task])

            consistency_predictions = []
            for path_idx in range(current_config.num_consistency_paths):
                if path_idx == 0:
                    prompt_filepath = os.path.join(
                        prompts_responses_dir,
                        f"prompt_task{task_idx:03d}_query{query_idx_in_task:03d}.txt"
                    )
                    try:
                        with open(prompt_filepath, "w", encoding="utf-8") as pf:
                            pf.write(f"--- Task {task_idx}, Query {query_idx_in_task} ---\n")
                            pf.write(f"True Label: {task_query_labels[query_idx_in_task]}\n")
                            pf.write(f"Task Classes: {task_specific_class_names}\n")
                            pf.write(f"CoT Mode: {cot_mode}\n")
                            pf.write("--- Prompt: ---\n")
                            pf.write(prompt_str)
                    except Exception:
                        pass

                llm_response = llm_api_caller.get_completion(prompt_str)
                total_llm_calls += 1

                response_filepath = os.path.join(
                    prompts_responses_dir,
                    f"response_task{task_idx:03d}_query{query_idx_in_task:03d}_path{path_idx:02d}.txt"
                )
                parsed_label = None
                if llm_response:
                    try:
                        with open(response_filepath, "w", encoding="utf-8") as rf:
                            rf.write(f"HRRP File: {task_query_filenames[query_idx_in_task]}\n\n{llm_response}")
                    except Exception:
                        pass
                    open_ended = not current_config.prompt_include_candidate_list or \
                                 not current_config.prompt_include_output_format
                    parsed_label = parse_llm_output_for_label(
                        llm_response, task_specific_class_names, open_ended_match=open_ended
                    )
                else:
                    try:
                        with open(response_filepath, "w", encoding="utf-8") as rf:
                            rf.write("LLM_RESPONSE_IS_NONE")
                    except Exception:
                        pass

                if parsed_label:
                    consistency_predictions.append(parsed_label)

            if consistency_predictions:
                final_predicted_label = Counter(consistency_predictions).most_common(1)[0][0]
            else:
                final_predicted_label = None

            all_query_pred_llm_original_labels.append(final_predicted_label)

    # --- Evaluation ---
    y_true_eval, y_pred_eval = [], []
    per_task_correct = []
    failed_count = 0
    for true_l, pred_l in zip(all_query_true_labels_original, all_query_pred_llm_original_labels):
        if pred_l is not None:
            y_true_eval.append(true_l)
            y_pred_eval.append(pred_l)
            per_task_correct.append(1 if true_l == pred_l else 0)
        else:
            failed_count += 1

    valid_preds_count = len(y_true_eval)
    print(f"\nLLM Complete. Valid: {valid_preds_count}/{len(all_query_true_labels_original)}. Failed: {failed_count}.")

    acc_ci = {'mean': 0.0, 'margin': 0.0, 'ci_lower': 0.0, 'ci_upper': 0.0}
    f1_ci = {'mean': 0.0, 'margin': 0.0, 'ci_lower': 0.0, 'ci_upper': 0.0}

    if valid_preds_count > 0:
        y_true_encoded = label_encoder.transform(y_true_eval)
        y_pred_encoded = label_encoder.transform(y_pred_eval)
        class_names = list(label_encoder.classes_)

        cm_save_path = os.path.join(
            specific_run_results_dir,
            f"Confusion_Matrix_{dataset_key}_{model_name_sanitized}_K{fsl_cfg['k_shot_support']}.png"
        )
        draw_confusion_matrix(
            label_true=y_true_encoded, label_pred=y_pred_encoded,
            label_name=class_names,
            title=f"Confusion Matrix ({dataset_key}, {model_name_sanitized})",
            pdf_save_path=cm_save_path, dpi=300
        )

        acc_ci = calculate_confidence_interval_95(per_task_correct)
        f1_ci = calculate_f1_confidence_interval_95(y_true_encoded, y_pred_encoded)

        print(f"Accuracy: {acc_ci['mean']:.4f}+-{acc_ci['margin']:.4f} "
              f"[{acc_ci['ci_lower']:.4f}, {acc_ci['ci_upper']:.4f}]")
        print(f"F1-Macro: {f1_ci['mean']:.4f}+-{f1_ci['margin']:.4f} "
              f"[{f1_ci['ci_lower']:.4f}, {f1_ci['ci_upper']:.4f}]")

    # --- CSV Output ---
    output_data_row = {
        'dataset_key': dataset_key,
        'model_name': current_config.model_name,
        'api_provider': current_config.api_provider,
        'experiment_tag': current_config.experiment_tag,
        'snr_db': getattr(current_config, 'snr_db', None),
        'sc_method': current_config.sc_extraction_config.get('method', 'N/A'),
        'cot_mode': getattr(current_config, 'cot_mode', 'physics'),
        'dynamic_neighbors': getattr(current_config, 'use_dynamic_neighbors', False),
        'n_way': fsl_cfg['n_way'],
        'k_shot_support': fsl_cfg['k_shot_support'],
        'q_shot_query': fsl_cfg['q_shot_query'],
        'num_fsl_tasks': fsl_cfg['num_fsl_tasks'],
        'limit_test_samples': current_config.limit_test_samples,
        'temperature_llm': effective_temperature,
        'max_tokens_completion': current_config.llm_caller_params['max_tokens_completion'],
        'num_consistency_paths': current_config.num_consistency_paths,
        'prompt_sys_instr': current_config.prompt_include_system_instruction,
        'prompt_bg_know': current_config.prompt_include_background_knowledge,
        'prompt_cand_list': current_config.prompt_include_candidate_list,
        'prompt_out_fmt': current_config.prompt_include_output_format,
        'sc_max_centers': current_config.sc_extraction_config['max_centers_to_keep'],
        'sc_amp_prec': current_config.sc_encoding_config['precision_amp'],
        'accuracy': f"{acc_ci['mean']:.4f}",
        'accuracy_margin': f"{acc_ci['margin']:.4f}",
        'f1_macro': f"{f1_ci['mean']:.4f}",
        'f1_macro_margin': f"{f1_ci['margin']:.4f}",
        'valid_preds_count': valid_preds_count,
        'total_queries_eval': len(all_query_true_labels_original),
        'total_llm_api_calls': total_llm_calls,
    }
    return output_data_row


def main():
    parser = argparse.ArgumentParser(description="PG-LLMs experiment runner.")

    # Model / API
    parser.add_argument("--model_name", type=str, required=True)
    parser.add_argument("--api_key", type=str, required=True)
    parser.add_argument("--api_provider", type=str, required=True,
                        choices=["openai", "anthropic", "google", "deepseek_platform", "zhipuai_glm"])
    parser.add_argument("--base_url", type=str, default=None)
    parser.add_argument("--google_api_endpoint", type=str, default=None)

    # Dataset
    parser.add_argument("--dataset_key", type=str, default=DEFAULT_DATASET_KEY)
    parser.add_argument("--snr_db", type=float, default=None)
    parser.add_argument("--experiment_tag", type=str, default="")

    # FSL setup
    parser.add_argument("--n_way", type=int, default=DEFAULT_FSL_TASK_SETUP["n_way"])
    parser.add_argument("--k_shot_support", type=int, default=DEFAULT_FSL_TASK_SETUP["k_shot_support"])
    parser.add_argument("--q_shot_query", type=int, default=DEFAULT_FSL_TASK_SETUP["q_shot_query"])
    parser.add_argument("--num_fsl_tasks", type=int, default=DEFAULT_FSL_TASK_SETUP["num_fsl_tasks"])
    parser.add_argument("--task_start_idx", type=int, default=0,
                        help="Skip first N tasks for incremental runs. Task indices are preserved in filenames.")
    parser.add_argument("--limit_test_samples", type=int, default=None)

    # LLM params
    parser.add_argument("--temperature", type=float, default=DEFAULT_LLM_CALLER_PARAMS["temperature"])
    parser.add_argument("--max_tokens_completion", type=int, default=DEFAULT_LLM_CALLER_PARAMS["max_tokens_completion"])
    parser.add_argument("--num_consistency_paths", type=int, default=DEFAULT_NUM_CONSISTENCY_PATHS)
    parser.add_argument("--consistency_temperature", type=float, default=DEFAULT_CONSISTENCY_TEMPERATURE)

    # Prompt ablation
    parser.add_argument("--prompt_no_system_instruction", action='store_true')
    parser.add_argument("--prompt_no_background_knowledge", action='store_true')
    parser.add_argument("--prompt_no_candidate_list", action='store_true')
    parser.add_argument("--prompt_no_output_format", action='store_true')

    # SC extraction
    parser.add_argument("--sc_method", type=str, default=None,
                        choices=["ista", "lista", "peak"], help="SC extraction method")
    parser.add_argument("--sc_max_centers_to_keep", type=int, default=None)
    parser.add_argument("--sc_encoding_precision_amp", type=int, default=None)

    # CoT mode
    parser.add_argument("--cot_mode", type=str, default=None,
                        choices=["standard", "physics"],
                        help="CoT reasoning mode (default: physics)")

    # Dynamic neighbors
    parser.add_argument("--use_dynamic_neighbors", action='store_true',
                        help="Enable DTW/KNN dynamic neighbor selection")
    parser.add_argument("--similarity_metric", type=str, default="euclidean_on_sc",
                        choices=["dtw_on_hrrp", "euclidean_on_hrrp", "euclidean_on_sc"])

    # Output
    parser.add_argument("--output_csv_llm", type=str, default="results/llm_experiments_log.csv")
    parser.add_argument("--results_base_dir", type=str, default=RESULTS_BASE_DIR)
    parser.add_argument("--force_data_preprocessing", action='store_true')

    args = parser.parse_args()

    # --- Build CurrentRunConfig ---
    class CurrentRunConfig:
        def __init__(self, cli_args):
            self.dataset_key = cli_args.dataset_key
            self.AVAILABLE_DATASETS = AVAILABLE_DATASETS

            dataset_config = get_dataset_config(self.dataset_key)
            self.TARGET_HRRP_LENGTH = dataset_config['target_hrrp_len']

            # --- Apply defaults ---
            self.snr_db = cli_args.snr_db
            self.PREPROCESS_MAT_TO_NPY = cli_args.force_data_preprocessing or \
                cli_args.sc_max_centers_to_keep is not None or \
                cli_args.sc_encoding_precision_amp is not None
            self.PROCESSED_DATA_DIR = PROCESSED_DATA_DIR
            self.TEST_SPLIT_SIZE = TEST_SPLIT_SIZE
            self.RANDOM_STATE = RANDOM_STATE

            # SC extraction config — explicit CLI arg overrides default
            self.sc_extraction_config = {**DEFAULT_SC_EXTRACTION_CONFIG}
            if cli_args.sc_method is not None:
                self.sc_extraction_config["method"] = cli_args.sc_method
            if cli_args.sc_max_centers_to_keep is not None:
                self.sc_extraction_config["max_centers_to_keep"] = cli_args.sc_max_centers_to_keep
            self.SCATTERING_CENTER_EXTRACTION = self.sc_extraction_config

            # SC encoding config
            self.sc_encoding_config = {**DEFAULT_SC_ENCODING_CONFIG}
            if cli_args.sc_encoding_precision_amp is not None:
                self.sc_encoding_config["precision_amp"] = cli_args.sc_encoding_precision_amp
            self.sc_encoding_config["TARGET_HRRP_LENGTH_INFO"] = self.TARGET_HRRP_LENGTH

            # FSL setup
            self.fsl_setup = {
                "enabled": True,
                "n_way": cli_args.n_way,
                "k_shot_support": cli_args.k_shot_support,
                "q_shot_query": cli_args.q_shot_query,
                "num_fsl_tasks": cli_args.num_fsl_tasks,
                "task_start_idx": cli_args.task_start_idx,
                "sc_feature_type_for_prototype": DEFAULT_FSL_TASK_SETUP["sc_feature_type_for_prototype"],
            }

            # LLM params
            self.llm_caller_params = {
                "temperature": cli_args.temperature,
                "top_p": DEFAULT_LLM_CALLER_PARAMS["top_p"],
                "max_tokens_completion": cli_args.max_tokens_completion,
                "frequency_penalty": DEFAULT_LLM_CALLER_PARAMS["frequency_penalty"],
                "presence_penalty": DEFAULT_LLM_CALLER_PARAMS["presence_penalty"],
                "api_retry_delay": DEFAULT_LLM_CALLER_PARAMS["api_retry_delay"],
                "max_retries": DEFAULT_LLM_CALLER_PARAMS["max_retries"],
            }

            self.model_name = cli_args.model_name
            self.api_key = cli_args.api_key
            self.api_provider = cli_args.api_provider
            self.base_url = cli_args.base_url
            self.google_api_endpoint = cli_args.google_api_endpoint

            self.limit_test_samples = cli_args.limit_test_samples or DEFAULT_LIMIT_TEST_SAMPLES
            self.RESULTS_BASE_DIR = cli_args.results_base_dir
            self.experiment_tag = cli_args.experiment_tag

            # Prompt ablation
            self.prompt_include_system_instruction = not cli_args.prompt_no_system_instruction
            self.prompt_include_background_knowledge = not cli_args.prompt_no_background_knowledge
            self.prompt_include_candidate_list = not cli_args.prompt_no_candidate_list
            self.prompt_include_output_format = not cli_args.prompt_no_output_format

            self.num_consistency_paths = cli_args.num_consistency_paths
            self.consistency_temperature = cli_args.consistency_temperature
            self.output_csv_llm = cli_args.output_csv_llm

            # Ablation flags
            self.cot_mode = cli_args.cot_mode or DEFAULT_COT_MODE
            self.use_dynamic_neighbors = cli_args.use_dynamic_neighbors
            self.similarity_metric = cli_args.similarity_metric

    config_obj = CurrentRunConfig(args)

    os.makedirs(os.path.dirname(config_obj.output_csv_llm) if os.path.dirname(config_obj.output_csv_llm) else "results",
                exist_ok=True)

    start_time_total = datetime.now()

    # Data preprocessing
    if config_obj.PREPROCESS_MAT_TO_NPY:
        print("\n--- Step 0: Data Preprocessing ---")
        prepare_npy_data_and_scattering_centers(config_obj)
    else:
        print("\n--- Step 0: Skipping preprocessing ---")

    # --- Run LLM FSL experiment ---
    if config_obj.sc_extraction_config["enabled"] and config_obj.fsl_setup["enabled"]:
        if args.num_fsl_tasks == 0 and args.model_name == "dummy_preprocess_check":
            print("Preprocessing check complete. Skipping LLM run.")
        else:
            experiment_results_row = run_fsl_experiment_main(config_obj)
            if experiment_results_row:
                fieldnames = list(experiment_results_row.keys())
                file_exists = os.path.isfile(config_obj.output_csv_llm)
                with open(config_obj.output_csv_llm, 'a', newline='') as csvfile:
                    writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
                    if not file_exists or os.path.getsize(config_obj.output_csv_llm) == 0:
                        writer.writeheader()
                    writer.writerow(experiment_results_row)
                print(f"LLM results appended to {config_obj.output_csv_llm}")

    print(f"\nRun finished. Total time: {datetime.now() - start_time_total}")


if __name__ == "__main__":
    main()
