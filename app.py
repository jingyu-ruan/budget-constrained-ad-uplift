"""Run the Gradio demo locally or deploy the repository as a Gradio Space."""

import os
from pathlib import Path
from tempfile import mkdtemp

import gradio as gr

from uplift.predict import ARTIFACTS, LABELS, Predictors, read_csv

SAMPLE = ARTIFACTS / "sample_candidates.csv"
PREDICTORS = Predictors()


def rank_candidates(upload, model, budget):
    if upload is None:
        raise gr.Error("Upload a CSV or load the sample candidates.")
    try:
        frame = read_csv(upload)
        ranked, expected = PREDICTORS.rank(frame, model, budget)
    except (ValueError, OSError) as error:
        raise gr.Error(str(error)) from error
    chosen = int(ranked["selected"].sum())
    result = Path(mkdtemp(prefix="uplift-ranking-")) / "ranked_candidates.csv"
    ranked.to_csv(result, index=False)
    summary = (
        f"**{chosen:,} of {len(frame):,} candidates selected** · "
        f"**{expected:+.2f}** model-estimated incremental visits for the selected group."
        "\n\nShowing up to 100 rows. The CSV contains the complete ranking."
    )
    return summary, ranked.head(100), str(result)


with gr.Blocks(title="Ad Uplift Planner", delete_cache=(3600, 3600)) as demo:
    gr.Markdown(
        "# Ad Uplift Planner\n"
        "Rank candidates by estimated incremental website visits at a fixed advertising budget."
    )
    with gr.Row():
        with gr.Column(scale=1):
            upload = gr.File(label="Candidates CSV", file_types=[".csv"], type="filepath")
            use_sample = gr.Button("Use sample candidates")
            model = gr.Dropdown(list((label, key) for key, label in LABELS.items()),
                                label="Model", value="dfum")
            budget = gr.Slider(0, 100, value=10, step=0.1, label="Budget (% of rows)")
            run = gr.Button("Rank candidates", variant="primary")
            gr.Markdown(
                "Upload up to 50,000 rows with numeric columns `f0` through `f11`. "
                "An optional `user_id` appears in the output. "
                "The budget selects the top floor(N × budget / 100) rows at equal cost."
            )
        with gr.Column(scale=2):
            summary = gr.Markdown("Load the sample or upload a CSV to begin.")
            results = gr.Dataframe(interactive=False,
                                   headers=["rank", "user_id", "input_row",
                                            "predicted_uplift_pp", "selected"],
                                   datatype=["number", "str", "number", "number", "bool"],
                                   label="Ranked candidates")
            export = gr.File(label="Download complete ranking", interactive=False)
    gr.Markdown(
        "Sample candidates are synthetic. Uplift is a model estimate in percentage points. "
        "Offline policy evaluation uses held-out Criteo data."
    )
    use_sample.click(lambda: str(SAMPLE), outputs=upload, api_name="sample")
    run.click(rank_candidates, inputs=[upload, model, budget],
              outputs=[summary, results, export], api_name="rank_candidates")

if __name__ == "__main__":
    demo.launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.environ.get("PORT", "7860")),
        allowed_paths=[str(SAMPLE)],
        max_file_size="20mb",
        show_error=True,
    )
