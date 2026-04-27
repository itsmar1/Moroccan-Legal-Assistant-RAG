import json
import time
from pathlib import Path
from dataclasses import dataclass, asdict
from loguru import logger
from tqdm import tqdm
from src.pipeline import MoroccanLegalRAG


@dataclass
class EvalResult:
    question_id:           str
    question:              str
    language:              str
    code_slug:             str
    ground_truth_article:  str
    # Retrieval metrics
    retrieved_article_ids: list[str]
    recall_at_3:           bool     # ground truth in top 3
    recall_at_10:          bool     # ground truth in top 10
    ground_truth_rank:     int      # rank of correct article (-1 if not found)
    # Generation metrics
    answer:                str
    cited_article_ids:     list[str]
    citation_hit:          bool     # correct article cited in answer
    answered:              bool     # system gave an answer (not "not found")
    # Timing
    latency_seconds:       float


def evaluate_retrieval(
    retrieved: list[dict],
    ground_truth_article: str,
) -> tuple[bool, bool, int]:
    """Check if ground truth article appears in retrieved candidates."""
    retrieved_ids = [r["article_id"] for r in retrieved]
    try:
        rank = retrieved_ids.index(ground_truth_article) + 1
    except ValueError:
        rank = -1
    return (
        rank != -1 and rank <= 3,   # recall@3
        rank != -1 and rank <= 10,  # recall@10
        rank,
    )


def evaluate_citation(
    citations: list,
    ground_truth_article: str,
) -> bool:
    """Check if the correct article was cited in the answer."""
    cited_ids = [c.article_id for c in citations]
    return ground_truth_article in cited_ids


def is_answered(answer: str) -> bool:
    """Check if the system gave a substantive answer vs. 'not found'."""
    not_found_phrases = [
        "لم أجد",
        "لا يوجد نص",
        "غير متوفر",
        "not found",
        "no specific",
        "cannot find",
        "je n'ai pas trouvé",
    ]
    answer_lower = answer.lower()
    return not any(phrase in answer_lower for phrase in not_found_phrases)


def run_evaluation(
    ground_truth_path: Path = Path("data/eval/ground_truth.jsonl"),
    output_path: Path = Path("evaluation/results/eval_results.jsonl"),
    max_questions: int | None = None,
    delay_between_calls: float = 6.0,  # seconds between API calls
) -> dict:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    questions = [
        json.loads(line)
        for line in ground_truth_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if max_questions:
        questions = questions[:max_questions]

    # Skip already-evaluated questions (resume support)
    completed_ids = set()
    if output_path.exists():
        for line in output_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                completed_ids.add(json.loads(line)["question_id"])
        logger.info(f"Resuming — {len(completed_ids)} already completed")

    questions = [q for q in questions if q["id"] not in completed_ids]
    logger.info(f"Evaluating {len(questions)} remaining questions")

    rag = MoroccanLegalRAG(llm_backend="groq")
    results = []

    with open(output_path, "a", encoding="utf-8") as out_f:
        for q in tqdm(questions, desc="Evaluating"):
            start = time.time()
            retries = 3
            for attempt in range(retries):
                try:
                    response = rag.query(
                        question=q["question"],
                        code_slug=q.get("code_slug"),
                    )
                    latency = time.time() - start

                    retrieved_ids = [r["article_id"] for r in response.retrieved]
                    recall3, recall10, rank = evaluate_retrieval(
                        response.retrieved,
                        q["ground_truth_article"],
                    )
                    citation_hit = evaluate_citation(
                        response.citations,
                        q["ground_truth_article"],
                    )

                    result = EvalResult(
                        question_id           = q["id"],
                        question              = q["question"],
                        language              = q["language"],
                        code_slug             = q["code_slug"],
                        ground_truth_article  = q["ground_truth_article"],
                        retrieved_article_ids = retrieved_ids,
                        recall_at_3           = recall3,
                        recall_at_10          = recall10,
                        ground_truth_rank     = rank,
                        answer                = response.answer,
                        cited_article_ids     = [c.article_id for c in response.citations],
                        citation_hit          = citation_hit,
                        answered              = is_answered(response.answer),
                        latency_seconds       = round(latency, 2),
                    )
                    results.append(result)
                    out_f.write(json.dumps(asdict(result), ensure_ascii=False) + "\n")
                    out_f.flush()

                    # Respectful delay between calls
                    time.sleep(delay_between_calls)
                    break

                except Exception as e:
                    err_str = str(e)
                    if "429" in err_str and "retryDelay" in err_str:
                        # Extract retry delay from error message
                        import re
                        match = re.search(r"retryDelay.*?(\d+)s", err_str)
                        wait = int(match.group(1)) + 5 if match else 60
                        logger.warning(f"Rate limited on {q['id']}, waiting {wait}s (attempt {attempt+1}/{retries})")
                        time.sleep(wait)
                    else:
                        logger.error(f"Failed on {q['id']}: {e}")
                        break

    return compute_metrics(results)


def compute_metrics(results: list[EvalResult]) -> dict:
    """Aggregate results into summary metrics."""
    n = len(results)
    if n == 0:
        return {}

    metrics = {
        "total_questions":   n,
        "recall_at_3":       sum(r.recall_at_3 for r in results) / n,
        "recall_at_10":      sum(r.recall_at_10 for r in results) / n,
        "citation_accuracy": sum(r.citation_hit for r in results) / n,
        "answer_rate":       sum(r.answered for r in results) / n,
        "avg_latency_sec":   sum(r.latency_seconds for r in results) / n,
        "by_language": {},
        "by_code": {},
    }

    # Break down by language
    for lang in ["ar", "en", "fr"]:
        lang_results = [r for r in results if r.language == lang]
        if lang_results:
            metrics["by_language"][lang] = {
                "n":               len(lang_results),
                "recall_at_3":     sum(r.recall_at_3 for r in lang_results) / len(lang_results),
                "citation_accuracy": sum(r.citation_hit for r in lang_results) / len(lang_results),
                "answer_rate":     sum(r.answered for r in lang_results) / len(lang_results),
            }

    # Break down by legal code
    for code in ["family_code", "penal_code", "labor_code", "commercial_code", "constitution"]:
        code_results = [r for r in results if r.code_slug == code]
        if code_results:
            metrics["by_code"][code] = {
                "n":               len(code_results),
                "recall_at_3":     sum(r.recall_at_3 for r in code_results) / len(code_results),
                "citation_accuracy": sum(r.citation_hit for r in code_results) / len(code_results),
                "answer_rate":     sum(r.answered for r in code_results) / len(code_results),
            }

    return metrics


if __name__ == "__main__":
    # Quick smoke test — run first 5 questions only
    import sys
    max_q = int(sys.argv[1]) if len(sys.argv) > 1 else None  # was 5

    metrics = run_evaluation(max_questions=max_q)

    print("\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    print(json.dumps(metrics, indent=2, ensure_ascii=False))

    # Save metrics summary
    summary_path = Path("evaluation/results/metrics_summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    print(f"\nSaved to {summary_path}")