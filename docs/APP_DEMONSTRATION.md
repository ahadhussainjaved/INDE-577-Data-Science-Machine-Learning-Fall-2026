# Recorded application demonstration

Our concrete-strength workbench produced the **43.49 MPa** prediction shown below for the illustrative preset mixture. This page preserves the application result for readers reviewing the repository in a browser. The screenshot and JSON files are recorded evidence; the live form requires a local server using the [workbench setup instructions](../README.md#run-the-educational-workbench).

![Concrete workbench displaying its inputs and a 43.49 MPa prediction](images/workbench-prediction.jpg)

## Inputs and result

Ingredient quantities are kilograms per cubic metre of concrete; curing age is measured in days.

| Input | Entered value | Unit |
|---|---:|---|
| Cement | 350 | kg/m³ |
| Blast furnace slag | 0 | kg/m³ |
| Fly ash | 0 | kg/m³ |
| Water | 175 | kg/m³ |
| Superplasticizer | 5 | kg/m³ |
| Coarse aggregate | 1050 | kg/m³ |
| Fine aggregate | 800 | kg/m³ |
| Age | 28 | days |

| Displayed result | Value | Unit |
|---|---:|---|
| Predicted compressive strength | 43.49 | MPa |

The result is the model's point prediction for these inputs. It is not an error metric or a measured strength result. The preset illustrates the interface and does not certify structural safety or recommend a concrete design. Read the [product model card](PRODUCT_MODEL_CARD.md) for the evaluation boundaries and limitations.

## Recorded application responses

The saved request and responses expose the result and loaded-model identity behind the interface:

| Record | Purpose |
|---|---|
| [Prediction request](app-demo/prediction-request.json) | The eight entered feature values |
| [Prediction response](app-demo/prediction-response.json) | Predicted strength and response metadata |
| [Health response](app-demo/health-response.json) | Application readiness |
| [Model response](app-demo/model-response.json) | Loaded-model identity and contract |
| [Validation response](app-demo/validation-response.json) | Response to an invalid input example |
| [Metrics response](app-demo/metrics-response.json) | Request metrics from the recorded server session |
| [Smoke-test result](app-demo/smoke-test.json) | Recorded end-to-end verification result |
| [Capture metadata](app-demo/capture.json) | Capture timestamp, source commit, HTTP statuses and screenshot checksum |

The invalid-input request set `cement` to `-1` and kept all other preset inputs unchanged. The validation response records the resulting rejection. The screenshot prediction and saved JSON prediction came from separate requests within the same application run, so their request IDs differ.

The capture uses the verified local concrete artifact:

`sha256:2522eee4ff383d1caef6039e86a25e5bab63cea278ece6e921a2f41ee922e50a`

The artifact was prepared from the 850 development observations using the frozen procedure and saved final receipt. This demonstration reused that artifact; it did not repeat the final-test evaluation. Request IDs, timestamps, timings and locally generated artifact identities may differ between runs. The captured response files preserve the identities from this demonstration.

## Notebook and final-result evidence

The [notebook catalogue](../notebooks/README.md) provides the eleven executed investigations with retained outputs. The [final metrics](final_metrics.csv) and [final evaluation report](final_evaluation_report.md) remain the evidence for the one completed held-out evaluation. A single illustrative application prediction does not replace those comparisons, uncertainty estimates or failure analyses.
