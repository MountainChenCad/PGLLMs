"""Prompt construction, SC text encoding, and dynamic neighbor selection."""

import numpy as np
from tqdm import tqdm

def encode_single_sc_set_to_text(scattering_centers, encoding_config):
    """Encode the scattering center list of a single HRRP sample as text."""
    if not scattering_centers:
        return "No significant scattering centers detected."

    fmt = encoding_config.get("format", "list_of_dicts")
    prec_pos = encoding_config.get("precision_pos", 0)
    prec_amp = encoding_config.get("precision_amp", 3)
    output_parts = []

    if fmt == "list_of_dicts":
        for sc in scattering_centers:
            if isinstance(sc, dict):
                pos, amp = sc['pos'], sc['amp']
            else: # tuple or list
                pos, amp = sc[0], sc[1]
            output_parts.append(f"  {{'range index': {pos:.{prec_pos}f}, 'normalized amplitude': {amp:.{prec_amp}f}}}")
        return "[\n" + ",\n".join(output_parts) + "\n]"
    elif fmt == "condensed_string":
        center_sep = encoding_config.get("center_separator", "; ")
        pos_amp_sep = encoding_config.get("pos_amp_separator", ":")
        for sc in scattering_centers:
            if isinstance(sc, dict):
                pos, amp = sc['pos'], sc['amp']
            else:
                pos, amp = sc[0], sc[1]
            output_parts.append(f"{pos:.{prec_pos}f}{pos_amp_sep}{amp:.{prec_amp}f}")
        return center_sep.join(output_parts)
    else:
        raise ValueError(f"Unknown scattering center encoding format: {fmt}")

def encode_all_sc_sets_to_text(all_scattering_centers_data, encoding_config):
    """Encode scattering center data of a batch of HRRP samples to a list of texts."""
    encoded_texts = []
    for sc_set in tqdm(all_scattering_centers_data, desc="Encoding scattering centers to text", leave=False):
        encoded_texts.append(encode_single_sc_set_to_text(sc_set, encoding_config))
    return encoded_texts


"""
Prompt constructor with 2 CoT (Chain-of-Thought) variants.

CoT Modes:
- "physics":   Physics-informed reasoning (DEFAULT)
               Span + Shift Invariance + Amplitude Topology
- "standard":  Generic reasoning
               "Observe test SCs -> Reference support samples -> Make judgment"
"""

FALLBACK_TARGET_HRRP_LENGTH = 1000


class PromptConstructorSC:
    def __init__(self, dataset_name_key, class_names_for_task, sc_encoding_config,
                 include_system_instruction=True,
                 include_background_knowledge=True,
                 include_candidate_list=True,
                 include_output_format_instruction=True,
                 cot_mode="physics"):
        """
        Args:
            cot_mode: "standard" | "physics"
        """
        self.dataset_name_key = dataset_name_key
        self.class_names_for_task = class_names_for_task
        self.sc_encoding_config = sc_encoding_config
        self.hrrp_length_info = self.sc_encoding_config.get('TARGET_HRRP_LENGTH_INFO', FALLBACK_TARGET_HRRP_LENGTH)
        self.cot_mode = cot_mode

        self.include_system_instruction = include_system_instruction
        self.include_background_knowledge = include_background_knowledge
        self.include_candidate_list = include_candidate_list
        self.include_output_format_instruction = include_output_format_instruction

        self.context_header = self._build_context_header_for_sc()

    def _build_context_header_for_sc(self):
        if self.cot_mode == "physics":
            return self._build_physics_cot_header()
        elif self.cot_mode == "standard":
            return self._build_standard_cot_header()
        else:
            raise ValueError(f"Unknown cot_mode: {self.cot_mode}")

    def _build_physics_cot_header(self):
        task_definition = (
            "You are a radar target recognition expert, skilled at identifying target types by analyzing their scattering center characteristics."
            "Your task is to accurately identify the target from a list of candidates based on the provided primary scattering center information (position index and relative amplitude)."
        )

        sc_description = (
             f"Scattering centers are extracted from a 1D HRRP of length {self.hrrp_length_info}. "
            "Follow these **Physics-Informed Matching Rules**:\n"
            "1. **Target Span (Physical Length)**: The absolute indices define the target's start and end. Calculate the **Span** (End Index - Start Index). Even if targets shift, their physical length (Span) stays roughly the same.\n"
            "2. **Shift Invariance**: The target may slide in the range window. A pattern at `[40, 100, 160]` is the SAME target as `[70, 130, 190]` (shifted by +30). **Look for a constant offset** that aligns the majority of peaks.\n"
            "3. **Amplitude Pattern**: Focus on the **Topology**: e.g., 'a dense cluster at the front, followed by a strong peak at the rear'. This shape is more reliable than comparing exact amplitude values of single points.\n"
        )

        if "simulated" in self.dataset_name_key.lower():
            dataset_info_prefix = "The data currently being analyzed originates from **simulated HRRP scattering center data**."
        elif "car_measured" in self.dataset_name_key.lower():
            dataset_info_prefix = "The data currently being analyzed originates from **measured vehicle HRRP scattering center data**."
        elif "measured" in self.dataset_name_key.lower():
            dataset_info_prefix = "The data currently being analyzed originates from **measured HRRP scattering center data**."
        else:
            dataset_info_prefix = "The data currently being analyzed is HRRP scattering center data."

        candidate_list_text = ""
        if self.include_candidate_list and self.class_names_for_task:
            candidate_list_text = f" Candidate target classes include: `{', '.join(self.class_names_for_task)}`."

        dataset_info = dataset_info_prefix + candidate_list_text

        reasoning_guidance_intro = "**Reasoning Steps:**\n"
        reasoning_step1 = (
            "1.  **Analyze Test Features**: \n"
            "    - **Span**: What is the range index range? (Start to End). What is the total length?\n"
            "    - **Topology**: Describe the pattern. (e.g., 'A dense cluster in the first half, followed by a peak in the second half').\n"
            "    - **Anchor**: Note the position of the Strongest Peak.\n"
        )
        reasoning_step2 = (
            "2.  **Compare to Support (Shift Check)**:\n"
            "    - **Span Match**: Does the Support Sample have a similar physical length (End - Start)?\n"
            "    - **Shift Calculation**: Calculate the actual offset: `Offset = Test_Anchor - Support_Anchor`. (Example: IF Test=159 and Support=189, THEN Offset=-30. **Use ACTUAL data values**). \n"
            "    - **Verification**: Apply this **Calculated Offset** to the Support Sample's clusters. Do they now align with the Test Sample's clusters?\n"
        )
        reasoning_step3 = "3.  **Conclude**: Select the class that matches the **Span** and aligns well after applying a **Constant Shift**.\n"

        output_format_instruction_text = (
            "4.  **Output Format**:\n"
            "    *   On the first line of your response, please clearly state the predicted target class in the format: `Predicted Target Class: [Fill in one of the candidate class names here]`\n"
            "    *   In subsequent lines, briefly state your main reasons for this judgment, e.g., based on the number, position, or specific pattern of scattering centers, or similarity to a reference sample."
        )

        reasoning_parts = []
        if self.include_system_instruction:
            reasoning_parts.extend([reasoning_step1, reasoning_step2, reasoning_step3])

        if self.include_output_format_instruction:
            if not self.include_system_instruction and reasoning_parts:
                output_format_instruction_text = output_format_instruction_text.replace("4.", f"{len(reasoning_parts) + 1}.")
            elif not self.include_system_instruction:
                output_format_instruction_text = output_format_instruction_text.replace("4.", "1.")
            reasoning_parts.append(output_format_instruction_text)

        full_reasoning_guidance = ""
        if reasoning_parts:
            full_reasoning_guidance = reasoning_guidance_intro + "".join(reasoning_parts)

        header_parts = []
        if self.include_system_instruction:
            header_parts.append(f"{task_definition}\n\n")
        if self.include_background_knowledge:
            header_parts.append(f"**Scattering Center Characteristics Overview:**\n{sc_description}\n\n")
        header_parts.append(f"**Current Dataset and Task:**\n{dataset_info}\n\n")
        if full_reasoning_guidance:
            header_parts.append(f"{full_reasoning_guidance}\n\n")
        header_parts.append("------------------------------------\n")
        return "".join(header_parts)

    def _build_standard_cot_header(self):
        task_definition = (
            "You are a radar target recognition expert, skilled at identifying target types "
            "by analyzing their scattering center characteristics. "
            "Your task is to accurately identify the target from a list of candidates based "
            "on the provided primary scattering center information (position index and relative amplitude)."
        )

        sc_description = (
            f"Scattering centers are extracted from a 1D HRRP of length {self.hrrp_length_info}. "
            "Scattering centers represent the primary regions where radar echo energy is concentrated. "
            "They typically correspond to geometric discontinuities, edges, and corners of the target. "
            "Key characteristics to analyze include:\n"
            "1. **Number of Scattering Centers**: How many significant peaks are detected?\n"
            "2. **Position Pattern**: Where are the peaks located along the range profile?\n"
            "3. **Amplitude Distribution**: Which peaks are strongest and what is the relative pattern?\n"
            "4. **Overall Shape**: The distribution pattern of scattering centers reveals the target's structure.\n"
        )

        if "simulated" in self.dataset_name_key.lower():
            dataset_info_prefix = "The data currently being analyzed originates from **simulated HRRP scattering center data**."
        elif "car_measured" in self.dataset_name_key.lower():
            dataset_info_prefix = "The data currently being analyzed originates from **measured vehicle HRRP scattering center data**."
        elif "measured" in self.dataset_name_key.lower():
            dataset_info_prefix = "The data currently being analyzed originates from **measured HRRP scattering center data**."
        else:
            dataset_info_prefix = "The data currently being analyzed is HRRP scattering center data."

        candidate_list_text = ""
        if self.include_candidate_list and self.class_names_for_task:
            candidate_list_text = f" Candidate target classes include: `{', '.join(self.class_names_for_task)}`."
        dataset_info = dataset_info_prefix + candidate_list_text

        reasoning_guidance_intro = "**Reasoning Steps:**\n"
        reasoning_step1 = (
            "1.  **Examine the Test Sample's Scattering Centers**: \n"
            "    - Note how many scattering centers are present.\n"
            "    - Identify the positions and relative amplitudes of the key peaks.\n"
            "    - Describe the overall pattern and distribution.\n"
        )
        reasoning_step2 = (
            "2.  **Reference Support Set Examples**: \n"
            "    - Compare the test sample's scattering center pattern against each support example.\n"
            "    - Look for similarities in peak count, position distribution, and amplitude pattern.\n"
            "    - Consider which support class shows the closest match in overall scattering center characteristics.\n"
        )
        reasoning_step3 = (
            "3.  **Make a Comprehensive Judgment**:\n"
            "    - Based on the comparison, determine which target class best matches the test sample.\n"
            "    - Provide your reasoning referencing specific scattering center features.\n"
        )

        output_format_instruction_text = (
            "4.  **Output Format**:\n"
            "    *   On the first line of your response, please clearly state the predicted target class "
            "in the format: `Predicted Target Class: [Fill in one of the candidate class names here]`\n"
            "    *   In subsequent lines, briefly state your main reasons for this judgment.\n"
        )

        reasoning_parts = []
        if self.include_system_instruction:
            reasoning_parts.extend([reasoning_step1, reasoning_step2, reasoning_step3])
        if self.include_output_format_instruction:
            if not self.include_system_instruction:
                output_format_instruction_text = output_format_instruction_text.replace("4.", "1.")
            reasoning_parts.append(output_format_instruction_text)

        full_reasoning_guidance = ""
        if reasoning_parts:
            full_reasoning_guidance = reasoning_guidance_intro + "".join(reasoning_parts)

        header_parts = []
        if self.include_system_instruction:
            header_parts.append(f"{task_definition}\n\n")
        if self.include_background_knowledge:
            header_parts.append(f"**Scattering Center Characteristics Overview:**\n{sc_description}\n\n")
        header_parts.append(f"**Current Dataset and Task:**\n{dataset_info}\n\n")
        if full_reasoning_guidance:
            header_parts.append(f"{full_reasoning_guidance}\n\n")
        header_parts.append("------------------------------------\n")
        return "".join(header_parts)

    def construct_prompt_with_sc(self, query_sc_text, neighbor_sc_examples=None):
        prompt = self.context_header

        if neighbor_sc_examples and len(neighbor_sc_examples) > 0:
            prompt += "**Support Set Examples:**\n"

            # Group support samples by class
            prototypes_by_class = {}
            for sc_text, class_label in neighbor_sc_examples:
                if class_label not in prototypes_by_class:
                    prototypes_by_class[class_label] = []
                prototypes_by_class[class_label].append(sc_text)

            for class_label, prototypes in prototypes_by_class.items():
                prompt += f"\n--- Class `{class_label}` ---\n"
                prompt += f"This class has {len(prototypes)} support samples:\n"

                for i, prototype in enumerate(prototypes):
                    prompt += f" - Sample {i+1}:\n{prototype}\n"

            prompt += "------------------------------------\n"
        elif self.include_system_instruction:
            prompt += "**Note: No neighboring training samples (prototypes) are provided for this prediction (0-shot task). Please make your judgment based on the scattering center characteristics overview and your own knowledge.**\n"
            prompt += "------------------------------------\n"

        prompt += "**Test Sample Scattering Centers (Please predict based on this):**\n"
        prompt += f"{query_sc_text}\n\n"

        if self.include_output_format_instruction:
            prompt += "Please strictly follow the output format requirements.\n"
            prompt += "Predicted Target Class: "
        elif self.include_candidate_list:
            prompt += "Predicted Target Class: "
        else:
            prompt += "Your judgment is: "

        return prompt


"""
Dynamic neighbor selector: DTW + KNN for few-shot example selection.
Migrated from src1, adapted to use current experiments/ feature extraction.
"""

from scipy.spatial.distance import euclidean

try:
    from dtaidistance import dtw
    DTAIDISTANCE_AVAILABLE = True
except ImportError:
    DTAIDISTANCE_AVAILABLE = False


def calculate_dtw_distance_hrrp(seq1, seq2):
    if not DTAIDISTANCE_AVAILABLE:
        raise EnvironmentError("DTW requires dtaidistance. Install: pip install dtaidistance")
    return dtw.distance_fast(
        np.array(seq1, dtype=np.double),
        np.array(seq2, dtype=np.double),
        use_pruning=True
    )


def _sc_set_to_feature_vector(sc_set, max_centers, feature_type="pos_amp_flat"):
    """Convert a scattering center list to a fixed-length feature vector (internal use)."""
    if not sc_set:
        return np.zeros(max_centers * 2 if feature_type == "pos_amp_flat" else max_centers)

    def _get_pos(sc):
        return sc['pos'] if isinstance(sc, dict) else sc[0]

    def _get_amp(sc):
        return sc['amp'] if isinstance(sc, dict) else sc[1]

    if feature_type == "pos_amp_flat":
        ft = np.zeros(max_centers * 2)
        for i in range(min(len(sc_set), max_centers)):
            ft[i * 2] = _get_pos(sc_set[i])
            ft[i * 2 + 1] = _get_amp(sc_set[i])
        return ft
    elif feature_type == "amps_only_padded":
        ft = np.zeros(max_centers)
        for i in range(min(len(sc_set), max_centers)):
            ft[i] = _get_amp(sc_set[i])
        return ft
    elif feature_type == "pos_only_padded":
        ft = np.zeros(max_centers)
        for i in range(min(len(sc_set), max_centers)):
            ft[i] = _get_pos(sc_set[i])
        return ft
    raise ValueError(f"Unsupported SC feature type: {feature_type}")


def select_k_most_similar_from_support_pool(
    query_hrrp_if_needed,
    query_sc_list_if_needed,
    support_pool_hrrps,
    support_pool_sc_lists,
    support_pool_labels_original,
    support_pool_sc_texts_for_prompt,
    total_k_shots_for_prompt,
    similarity_metric,
    sc_extraction_config,
    sc_feature_type_for_similarity,
    dataset_key=None,
):
    """
    Select the k most similar examples from the support pool for a given query sample.

    Args:
        query_hrrp_if_needed: Query HRRP (for HRRP-based similarity)
        query_sc_list_if_needed: Query SC list (for SC-based similarity)
        support_pool_hrrps: Support pool HRRPs
        support_pool_sc_lists: Support pool SC lists
        support_pool_labels_original: Support pool labels
        support_pool_sc_texts_for_prompt: Support pool SC texts (for prompt construction)
        total_k_shots_for_prompt: Total k examples to select
        similarity_metric: "dtw_on_hrrp", "euclidean_on_hrrp", or "euclidean_on_sc"
        sc_extraction_config: SC extraction configuration dict
        sc_feature_type_for_similarity: Feature type for SC-based similarity
        dataset_key: Dataset key for creating feature extractor (if SC extraction needed)

    Returns:
        List of (sc_text, label) tuples for the selected examples
    """
    if total_k_shots_for_prompt == 0 or not support_pool_hrrps.any():
        return []

    max_c = sc_extraction_config["max_centers_to_keep"]
    sc_method = sc_extraction_config.get("method", "peak")

    # 1. Prepare query feature for similarity calculation
    query_feature_for_sim_calc = None

    if similarity_metric == "euclidean_on_sc":
        current_query_sc_list = query_sc_list_if_needed
        if current_query_sc_list is None:
            if query_hrrp_if_needed is None:
                raise ValueError("euclidean_on_sc requires query HRRP or SC list")
            # Use factory extractor instead of hardcoded peak_detection
            # Lazy import to avoid circular dependency with pgllms.data
            from pgllms.data import create_feature_extractor
            extractor = create_feature_extractor(sc_method, dataset_key or "simulated")
            current_query_sc_list = extractor.extract_scattering_centers(
                query_hrrp_if_needed,
                max_centers_to_keep=max_c
            )
        query_feature_for_sim_calc = _sc_set_to_feature_vector(
            current_query_sc_list, max_c, sc_feature_type_for_similarity
        )
    elif similarity_metric in ["dtw_on_hrrp", "euclidean_on_hrrp"]:
        if query_hrrp_if_needed is None:
            raise ValueError(f"{similarity_metric} requires query HRRP")
        query_feature_for_sim_calc = query_hrrp_if_needed
    else:
        raise ValueError(f"Unsupported similarity metric: {similarity_metric}")

    # 2. Prepare support pool features
    support_pool_features_for_sim_calc = []
    if similarity_metric == "euclidean_on_sc":
        support_pool_features_for_sim_calc = np.array([
            _sc_set_to_feature_vector(sc_l, max_c, sc_feature_type_for_similarity)
            for sc_l in support_pool_sc_lists
        ])
    elif "on_hrrp" in similarity_metric:
        support_pool_features_for_sim_calc = support_pool_hrrps

    if len(support_pool_features_for_sim_calc) == 0:
        return []

    # 3. Compute distances
    distances_to_query = []
    for i in range(len(support_pool_features_for_sim_calc)):
        support_sample_feature = support_pool_features_for_sim_calc[i]
        dist = float('inf')
        if query_feature_for_sim_calc is not None and support_sample_feature is not None:
            if "euclidean" in similarity_metric:
                dist = euclidean(query_feature_for_sim_calc, support_sample_feature)
            elif similarity_metric == "dtw_on_hrrp":
                try:
                    dist = calculate_dtw_distance_hrrp(query_feature_for_sim_calc, support_sample_feature)
                except Exception:
                    dist = float('inf')
        distances_to_query.append((dist, i))

    # 4. Sort by distance and select top-k
    distances_to_query.sort(key=lambda x: x[0])

    selected_prompt_examples = []
    num_to_select = min(total_k_shots_for_prompt, len(distances_to_query))

    for i in range(num_to_select):
        _, pool_idx = distances_to_query[i]
        sc_text_for_prompt = support_pool_sc_texts_for_prompt[pool_idx]
        label_for_prompt = support_pool_labels_original[pool_idx]
        selected_prompt_examples.append((sc_text_for_prompt, label_for_prompt))

    return selected_prompt_examples
