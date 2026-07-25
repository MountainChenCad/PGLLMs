"""API callers for LLM providers (OpenAI / Anthropic / Google)."""

from abc import ABC, abstractmethod

class BaseCaller(ABC):
    def __init__(self, model_name, api_key, temperature, top_p, max_tokens_completion,
                 frequency_penalty, presence_penalty, api_retry_delay, max_retries, **kwargs):
        self.model_name = model_name
        self.api_key = api_key
        self.temperature = temperature
        self.top_p = top_p
        self.max_tokens_completion = max_tokens_completion
        self.frequency_penalty = frequency_penalty
        self.presence_penalty = presence_penalty
        self.api_retry_delay = api_retry_delay
        self.max_retries = max_retries
        self.kwargs = kwargs  # Extra subclass-specific options

        if not self.api_key or "YOUR_API_KEY" in self.api_key:
            raise ValueError(f"API key for {self.__class__.__name__} is not configured or is a placeholder.")

    @abstractmethod
    def get_completion(self, prompt_content):
        pass

    def _handle_error(self, e, current_retry):
        error_message = f"LLM API Error ({self.__class__.__name__}, model: {self.model_name}, attempt {current_retry+1}/{self.max_retries}): {str(e)}"
        # Try to extract SDK-specific error details (e.g., OpenAI's 'response' attribute)
        try:
            if hasattr(e, 'response') and e.response and hasattr(e.response, 'json'):
                error_message += f" | API Error Details: {e.response.json()}"
            elif hasattr(e, 'message'): # For Anthropic or other SDKs
                 error_message += f" | SDK Message: {e.message}"

        except Exception: # noqa
            pass # Avoid errors within error handling
        print(error_message)

import time
import json
from openai import OpenAI, APIConnectionError, RateLimitError, APIStatusError, APITimeoutError

class OpenAICaller(BaseCaller):
    def __init__(self, model_name, api_key, base_url=None, **kwargs):
        super().__init__(model_name, api_key, **kwargs)
        self.base_url = base_url

        client_args = {"api_key": self.api_key}
        if self.base_url:
            client_args["base_url"] = self.base_url

        try:
            self.client = OpenAI(**client_args)
        except Exception as e:
            raise ValueError(f"Failed to initialize OpenAI client: {e}")

    def get_completion(self, prompt_content):
        retries = 0

        max_tokens_param_name = "max_tokens"  # Default; reasoning models use max_completion_tokens

        # Models that use reasoning tokens (o1, o3, o4 series)
        reasoning_models = ["o1", "o3", "o4"]
        uses_reasoning = False

        # Special models that need the v1/responses endpoint
        response_endpoint_models = ["o1-pro"]
        uses_response_endpoint = False

        model_lower = self.model_name.lower()

        for special_model in response_endpoint_models:
            if special_model in model_lower:
                uses_response_endpoint = True
                print(f"  Note: Model {self.model_name} requires special API endpoint")
                break

        for model_prefix in reasoning_models:
            if model_prefix in model_lower:
                max_tokens_param_name = "max_completion_tokens"
                uses_reasoning = True
                print(f"  Note: Model {self.model_name} uses reasoning. Using '{max_tokens_param_name}'")
                break

        # Reasoning models need extra tokens for thinking
        effective_max_tokens = self.max_tokens_completion
        if uses_reasoning:
            effective_max_tokens = max(10000, self.max_tokens_completion * 8)
            print(f"  Increased max_completion_tokens to {effective_max_tokens} for reasoning model")

        while retries < self.max_retries:
            try:
                if uses_response_endpoint:
                    # Special-endpoint models (e.g., o1-pro): fall back to the
                    # legacy completions API instead of chat completions
                    print(f"  Using completions API for {self.model_name}")

                    # Convert chat format to a simple instruction-style completion prompt
                    formatted_prompt = f"Instructions: You are a helpful assistant.\n\nUser: {prompt_content}\n\nAssistant:"

                    try:
                        response = self.client.completions.create(
                            model=self.model_name,
                            prompt=formatted_prompt,
                            max_tokens=effective_max_tokens,
                            temperature=self.temperature,
                            top_p=self.top_p,
                            frequency_penalty=self.frequency_penalty,
                            presence_penalty=self.presence_penalty
                        )

                        if response.choices and len(response.choices) > 0:
                            content = response.choices[0].text
                            if content:
                                return content.strip()
                            else:
                                print(f"Warning: Empty content from {self.model_name}")
                                return None
                        else:
                            print(f"Warning: No choices in completions response")
                            return None

                    except Exception as completion_error:
                        print(f"  Completions API also failed: {completion_error}")
                        print(f"  Model {self.model_name} may not be accessible via this proxy")
                        return None

                else:
                    api_params = {
                        "model": self.model_name,
                        "messages": [{"role": "user", "content": prompt_content}],
                        "temperature": self.temperature,
                        "top_p": self.top_p,
                        max_tokens_param_name: effective_max_tokens,
                        "frequency_penalty": self.frequency_penalty,
                        "presence_penalty": self.presence_penalty,
                        "stream": False
                    }

                    # Cap temperature for reasoning models to get more consistent output
                    if uses_reasoning:
                        api_params["temperature"] = min(0.3, self.temperature)

                    # Special handling for Qwen models
                    if "qwen" in model_lower:
                        if "extra_body" not in api_params:
                            api_params["extra_body"] = {}
                        api_params["extra_body"]["enable_thinking"] = False

                    # Special handling for DeepSeek models: disable thinking/chain-of-thought
                    if "deepseek" in model_lower:
                        if "extra_body" not in api_params:
                            api_params["extra_body"] = {}
                        api_params["extra_body"]["thinking"] = {"type": "disabled"}

                    response = self.client.chat.completions.create(**api_params)

                    if response.choices and len(response.choices) > 0:
                        choice = response.choices[0]

                        # Debug info for reasoning models
                        if uses_reasoning and hasattr(response, 'usage'):
                            reasoning_tokens = getattr(response.usage, 'reasoning_tokens', 0)
                            if reasoning_tokens > 0:
                                print(f"  Reasoning tokens used: {reasoning_tokens}")

                        if hasattr(choice, 'message') and hasattr(choice.message, 'content'):
                            content = choice.message.content

                            if content:
                                # Strip potential answer wrappers from reasoning-model output
                                if uses_reasoning:
                                    content = content.strip()
                                    if content.startswith("<answer>") and content.endswith("</answer>"):
                                        content = content[8:-9].strip()

                                return content
                            else:
                                print(f"Warning: Empty content from {self.model_name}")
                                print(f"  Finish reason: {getattr(choice, 'finish_reason', 'unknown')}")
                                print(f"  Usage: {getattr(response, 'usage', 'N/A')}")

                                # Empty content with 'length' finish reason on a reasoning
                                # model usually means the token budget was exhausted
                                if uses_reasoning and getattr(choice, 'finish_reason', '') == 'length':
                                    print(f"  Token limit reached. Consider increasing max_completion_tokens further.")
                                    if retries == 0 and effective_max_tokens < 4000:
                                        effective_max_tokens = 4000
                                        print(f"  Retrying with {effective_max_tokens} tokens...")
                                        continue

                                return None
                        else:
                            print(f"Warning: No message.content in response")
                            return None
                    else:
                        print(f"Warning: No choices in response")
                        return None

            except (APIConnectionError, RateLimitError, APIStatusError, APITimeoutError) as e:
                self._handle_error(e, retries)

                # Detect models that require the v1/responses endpoint
                error_str = str(e).lower()
                if "v1/responses" in error_str or "not in v1/chat/completions" in error_str:
                    print(f"  Model {self.model_name} requires different API endpoint")
                    if self.model_name not in response_endpoint_models:
                        response_endpoint_models.append(self.model_name)
                        uses_response_endpoint = True
                        print(f"  Added {self.model_name} to special endpoint list, retrying...")
                        continue

                retries += 1
                if retries < self.max_retries:
                    print(f"Retrying in {self.api_retry_delay} seconds...")
                    time.sleep(self.api_retry_delay)
                else:
                    print("Max retries reached for OpenAI API call.")
                    return None

            except Exception as e:
                self._handle_error(e, retries)

                error_str = str(e).lower()
                if "maximum context length" in error_str:
                    print(f"  Context length exceeded. Try reducing prompt or max_tokens.")
                    return None

                retries += 1
                if retries < self.max_retries:
                    print(f"Retrying in {self.api_retry_delay} seconds...")
                    time.sleep(self.api_retry_delay)
                else:
                    return None



class AnthropicCaller(BaseCaller):
    def __init__(self, model_name, api_key, base_url=None, **kwargs):  # base_url for proxy
        super().__init__(model_name, api_key, **kwargs)
        self.base_url = base_url

        # Lazy import: the anthropic SDK is only required when this caller is used
        try:
            from anthropic import Anthropic
        except ImportError:
            raise ImportError(
                "The 'anthropic' package is required for AnthropicCaller. "
                "Install it with: pip install anthropic"
            )

        client_args = {"api_key": self.api_key}
        if self.base_url:
            client_args["base_url"] = self.base_url

        try:
            self.client = Anthropic(**client_args)
        except Exception as e:
            raise ValueError(f"Failed to initialize Anthropic client: {e}")

    def get_completion(self, prompt_content):
        # Lazy import: Anthropic error classes (SDK already required by __init__)
        from anthropic import APIConnectionError, RateLimitError, APIStatusError, APITimeoutError

        # prompt_content contains everything the user role should say (no separate system prompt)
        retries = 0
        while retries < self.max_retries:
            try:
                message = self.client.messages.create(
                    model=self.model_name,
                    max_tokens=self.max_tokens_completion,
                    messages=[
                        {
                            "role": "user",
                            "content": prompt_content,
                        }
                    ],
                    temperature=self.temperature,
                )

                if message.content and isinstance(message.content, list) and \
                        len(message.content) > 0 and hasattr(message.content[0], 'text'):
                    return message.content[0].text.strip()
                else:
                    print(f"Anthropic API returned unexpected content structure: {message.content}")
                    return None

            except (APIConnectionError, RateLimitError, APIStatusError, APITimeoutError) as e:
                self._handle_error(e, retries)
                retries += 1
                if retries < self.max_retries:
                    print(f"Retrying in {self.api_retry_delay} seconds...")
                    time.sleep(self.api_retry_delay)
                else:
                    print("Max retries reached for Anthropic API call.")
                    return None
            except Exception as e:
                self._handle_error(e, retries)
                print("An unexpected error occurred with Anthropic API call. Stopping retries for this call.")
                return None


class GoogleCaller(BaseCaller):
    def __init__(self, model_name, api_key, google_api_endpoint=None, **kwargs):
        super().__init__(model_name, api_key, **kwargs)
        self.api_endpoint = google_api_endpoint

        # Lazy import: the google-generativeai SDK is only required when this caller is used
        try:
            import google.generativeai as genai
        except ImportError:
            raise ImportError(
                "The 'google-generativeai' package is required for GoogleCaller. "
                "Install it with: pip install google-generativeai"
            )
        self._genai = genai

        try:
            genai.configure(
                api_key=self.api_key,
                transport="rest",
                client_options={"api_endpoint": self.api_endpoint} if self.api_endpoint else None,
            )
            self.model = genai.GenerativeModel(self.model_name)
        except Exception as e:
            raise ValueError(f"Failed to initialize Google GenAI client or model: {e}")

    def get_completion(self, prompt_content):
        # Lazy import: only needed when a Google API call is actually made
        from google.api_core import exceptions as google_exceptions

        genai = self._genai
        retries = 0
        generation_config = genai.types.GenerationConfig(
            max_output_tokens=self.max_tokens_completion,
            temperature=self.temperature,
            top_p=self.top_p
        )

        # More permissive safety settings for technical content
        safety_settings = [
            {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
            {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
        ]

        while retries < self.max_retries:
            try:
                response = self.model.generate_content(
                    prompt_content,
                    generation_config=generation_config,
                    safety_settings=safety_settings
                )

                # Finish reasons: 1 = STOP (normal), 2 = SAFETY (blocked),
                # 3 = MAX_TOKENS, 4 = RECITATION, 5 = OTHER
                if response.candidates:
                    candidate = response.candidates[0]
                    finish_reason = getattr(candidate, 'finish_reason', None)

                    if finish_reason:
                        print(f"Finish reason: {finish_reason}")

                    if finish_reason == 2:  # SAFETY
                        print(f"Content blocked by safety filters for model {self.model_name}")
                        if hasattr(response, 'prompt_feedback'):
                            print(f"Prompt feedback: {response.prompt_feedback}")

                        # For technical content like radar data, safety blocks are often
                        # false positives; retry once with a clarified technical context
                        if retries == 0:
                            modified_prompt = (
                                    "This is a technical analysis task for radar signal processing research. "
                                    "The following content contains technical data only:\n\n" + prompt_content
                            )
                            retries += 1
                            print("Retrying with clarified technical context...")
                            response = self.model.generate_content(
                                modified_prompt,
                                generation_config=generation_config,
                                safety_settings=safety_settings
                            )
                        else:
                            return None

                    if hasattr(candidate, 'content') and hasattr(candidate.content, 'parts'):
                        parts = candidate.content.parts
                        if parts and len(parts) > 0:
                            text = parts[0].text if hasattr(parts[0], 'text') else None
                            if text:
                                return text.strip()

                    # Empty response with STOP finish reason
                    if finish_reason == 1:  # STOP
                        print(f"Model returned empty response with STOP finish reason")
                        return None

                # Manual extraction fallback (handles the "requires valid Part" error)
                if hasattr(response, '_result') and hasattr(response._result, 'candidates'):
                    for cand in response._result.candidates:
                        if hasattr(cand, 'content') and hasattr(cand.content, 'parts'):
                            for part in cand.content.parts:
                                if hasattr(part, 'text') and part.text:
                                    return part.text.strip()

                print(f"No valid content in response from {self.model_name}")
                return None

            except ValueError as e:
                # Handle the specific "response.text" error
                if "response.text" in str(e) and "finish_reason" in str(e):
                    print(f"Response blocked or invalid. Details: {e}")

                    if "finish_reason] is 2" in str(e):
                        print("Content was blocked by safety filters")
                        if retries == 0:
                            retries += 1
                            print("Retrying with modified approach...")
                            continue

                    return None
                else:
                    raise

            except (google_exceptions.ResourceExhausted,
                    google_exceptions.DeadlineExceeded,
                    google_exceptions.ServiceUnavailable,
                    google_exceptions.InternalServerError) as e:
                self._handle_error(e, retries)
                retries += 1
                if retries < self.max_retries:
                    wait_time = self.api_retry_delay * (2 ** (retries - 1))  # Exponential backoff
                    print(f"Retrying in {wait_time} seconds...")
                    time.sleep(wait_time)
                else:
                    print("Max retries reached for Google API call.")
                    return None

            except Exception as e:
                self._handle_error(e, retries)

                error_msg = str(e).lower()
                if "not found" in error_msg:
                    print(f"Model '{self.model_name}' not found. Please check the model name.")
                    print("Available Gemini models: gemini-1.5-pro, gemini-1.5-flash, gemini-pro")
                    return None

                retries += 1
                if retries < self.max_retries:
                    print(f"Retrying in {self.api_retry_delay} seconds...")
                    time.sleep(self.api_retry_delay)
                else:
                    print(f"Unexpected error with Google API: {type(e).__name__}: {e}")
                    return None

