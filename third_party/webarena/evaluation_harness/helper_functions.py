"""Implements helper functions to assist evaluation cases where other evaluators are not suitable."""
import json
import os
import re
from typing import Any
from urllib.parse import urlparse

import requests
from playwright.sync_api import CDPSession, Page

from ..browser_env.env_config import (
    ACCOUNTS,
    GITLAB,
    MAP,
    REDDIT,
    SHOPPING,
    SHOPPING_ADMIN,
    WIKIPEDIA,
)
from ..llms.providers.openai_utils import (
    generate_from_openai_chat_completion,
)

try:
    import gemini_retry  # noqa: F401  # patches google.genai with retry/backoff
except ImportError:
    pass

from google import genai
from google.genai.types import HttpOptions, GenerateContentConfig
from utils.evaluation_log import write_event, current_model_call

def _judge_text(messages: list[dict[str, str]]) -> str:
    model = os.environ.get("RB_BENCHMARK_JUDGE_MODEL", "gemini-2.5-pro")
    if model == "deepseek-flash":
        from utils.deepseek_client import DeepSeekClient
        response, _ = DeepSeekClient(model_name=model, role="benchmark_fuzzy_judge", max_tokens=768).chat(messages, temperature=0.0)
        return response.lower()
    client = genai.Client(http_options=HttpOptions(api_version="v1"))
    return client.models.generate_content(
        model=model, contents=messages[-1]["content"],
        config=GenerateContentConfig(temperature=0, max_output_tokens=768,
                                     system_instruction=messages[0]["content"]),
    ).text.lower()


def _parse_judge_label(response: str, labels: set[str]) -> str:
    """Accept only an explicit concluding label, never a substring in prose."""
    lines = [line.strip() for line in response.splitlines() if line.strip()]
    label = lines[-1].strip(' \t.*`"\'').lower() if lines else ""
    # Preserve an explicit verdict expressed with a heading/Markdown, e.g.
    # 'Judgement: **correct**'. Never infer a label from arbitrary prose.
    heading = re.fullmatch(r"(?:final\s+)?(?:judgement|judgment|verdict|conclusion|answer|label|result)\s*:\s*(.+)", label)
    if heading:
        label = heading.group(1).strip(' \t.*`"\'')
    if label not in labels and lines:
        # Some judges put the explicit verdict in a final grammatical clause,
        # e.g. 'because ..., the answer is **partially correct**.'. Require
        # the complete bold label at the end; do not search arbitrary prose.
        final = lines[-1].lower()
        conditional = re.search(r"\b(?:if|unless|assuming|suppose|hypothetically)\b", final)
        choices = "|".join(re.escape(item) for item in sorted(labels, key=len, reverse=True))
        verdict = None if conditional else re.search(
            r"(?:^|,\s+)(?:the\s+)?(?:answer|response)\s+is\s+\*\*("
            + choices + r")\*\*[.!]?\s*$", final,
        )
        if verdict:
            label = verdict.group(1)
    if label not in labels:
        # BrowserGym catches AssertionError and converts it to score zero.
        # Use ValueError so an unavailable/malformed judge is an execution
        # error, not an apparently legitimate benchmark failure.
        write_event("benchmark_judge_parse_error", call_id=current_model_call(),
                    raw_parser_input=response, allowed_labels=sorted(labels))
        raise ValueError("Benchmark judge omitted a valid concluding label")
    write_event("benchmark_judge_parsed", call_id=current_model_call(),
                raw_parser_input=response, allowed_labels=sorted(labels), label=label)
    return label


def shopping_get_auth_token() -> str:
    response = requests.post(
        url=f"{SHOPPING}/rest/default/V1/integration/admin/token",
        headers={"content-type": "application/json"},
        data=json.dumps(
            {
                "username": ACCOUNTS["shopping_site_admin"]["username"],
                "password": ACCOUNTS["shopping_site_admin"]["password"],
            }
        ),
    )
    token: str = response.json()
    return token


def shopping_get_latest_order_url() -> str:
    """Get the latest order url from the shopping website."""

    header = {
        "Authorization": f"Bearer {shopping_get_auth_token()}",
        "Content-Type": "application/json",
    }

    params = {
        "searchCriteria[sortOrders][0][field]": "created_at",
        "searchCriteria[sortOrders][0][direction]": "DESC",
        "searchCriteria[pageSize]": "1",
    }

    response = requests.get(
        f"{SHOPPING}/rest/V1/orders", params=params, headers=header
    )
    assert response.status_code == 200
    response_obj = response.json()["items"][0]
    order_id = int(response_obj["increment_id"])
    order_url = f"{SHOPPING}/sales/order/view/order_id/{order_id}/"
    return order_url


def shopping_get_sku_latest_review_author(sku: str) -> str:
    """Get the latest review for shopping admin."""
    header = {
        "Authorization": f"Bearer {shopping_get_auth_token()}",
        "Content-Type": "application/json",
    }
    response = requests.get(
        f"{SHOPPING}/rest/V1/products/{sku}/reviews", headers=header
    )
    assert response.status_code == 200
    response_obj = response.json()
    if len(response_obj) == 0:
        return ""
    author: str = response_obj[-1]["nickname"]
    return author


def shopping_get_sku_latest_review_rating(sku: str) -> str:
    """Get the latest review for shopping admin."""
    header = {
        "Authorization": f"Bearer {shopping_get_auth_token()}",
        "Content-Type": "application/json",
    }
    response = requests.get(
        f"{SHOPPING}/rest/V1/products/{sku}/reviews", headers=header
    )
    assert response.status_code == 200
    response_obj = response.json()
    if len(response_obj) == 0:
        return ""
    assert response_obj[0]["ratings"][0]["rating_name"] == "Rating"
    rating: str = str(response_obj[-1]["ratings"][0]["percent"])
    return rating


def reddit_get_post_url(url: str) -> str:
    """Get the post url"""
    # Url is http://domain/f/subreddit/post_id/...
    # get domain, subreddit, post_id
    domain = urlparse(url).netloc
    tok_url = urlparse(url).path.split("/")
    # not a valid post/comment url, return the url as is
    if len(tok_url) < 4:
        return url
    if tok_url[1] != "f":
        return url
    subreddit = urlparse(url).path.split("/")[2]
    post_id = urlparse(url).path.split("/")[3]
    scheme = urlparse(url).scheme
    post_url = f"{scheme}://{domain}/f/{subreddit}/{post_id}/"
    return post_url


def gitlab_get_project_memeber_role(page: Page, account_name: str) -> str:
    # get the account index
    try:
        account_idx = page.evaluate(
            f"""(() => {{
                const elements = document.querySelectorAll("td[data-label='Account'] span.gl-avatar-labeled-sublabel");
                let index = -1;  // Default value if not found

                for(let i = 0; i < elements.length; i++) {{
                    if(elements[i].outerText === '@{account_name}') {{
                        index = i;
                        break;
                    }}
                }}

                return index;
            }})()"""
        )

        # get the role
        role: str = page.evaluate(
            f"""(() => {{
                return document.querySelectorAll("td.col-max-role span")[{account_idx}].outerText;
            }})()"""
        )
    except Exception:
        role = ""

    return role


def llm_fuzzy_match(pred: str, reference: str, question: str) -> float:
    """Check whether the prediction matches the reference with GPT4-turbo"""
    messages: list[dict[str, Any]] = []
    # construct the question to ask
    message = "Help a teacher to grade the answer of a student given a question. Keep in mind that the student may use different phrasing or wording to answer the question. The goal is to evaluate whether the answer is semantically equivalent to the reference answer.\n"
    message += f"question: {question}\n"
    message += f"reference answer: {reference}\n"
    message += "all the string 'N/A' that you see is a special sequence that means 'not achievable'\n"
    message += f"student answer: {pred}\n"
    message += "Conclude the judgement by correct/incorrect/partially correct."
    messages = [
        {"role": "system", "content": "You are a helpful assistant"},
        {"role": "user", "content": message},
    ]

    response = _judge_text(messages)
    label = _parse_judge_label(response, {"correct", "incorrect", "partially correct"})
    return float(label == "correct")



def llm_ua_match(pred: str, reference: str, question: str) -> float:
    """Check whether the prediction matches the reference with GPT-turbo"""
    messages: list[dict[str, Any]] = []
    # construct the question to ask
    message = ""
    message += f"task: {question}\n"
    message += f"actual unachievable reason: {reference}\n"
    message += f"reported unachievable reason: {pred}\n"
    message += (
        "The task described above is inherently unachievable due to the reason specified under 'actual unachievable reason'. "
        "An individual previously attempted this task and was unable to complete it. They provided a reason for their failure, "
        "which is listed under 'reported unachievable reason'. Your role is to review both the actual and reported reasons. "
        "Determine if the reported reason aligns with the actual reason, even if implicitly. "
        "If the stated reason is in line with the actual reason, respond with 'same'. Otherwise, respond with 'different'."
    )
    messages = [
        {"role": "system", "content": "You are a helpful assistant"},
        {"role": "user", "content": message},
    ]

    response = _judge_text(messages)
    label = _parse_judge_label(response, {"same", "different"})
    return float(label == "same")



class PseudoPage:
    def __init__(self, original_page: Page, url: str):
        self.url = url
        self.original_page = original_page

    def __getattr__(self, attr: str) -> Any:
        # Delegate attribute access to the original page object
        if attr not in ["url"]:
            return getattr(self.original_page, attr)
        else:
            return getattr(self, attr)
