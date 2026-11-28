# Linear Algebra for Fast Inference

This project demonstrates using linear algebra for fast inference in machine learning and data science.

## Business context

Machine learning models often feel like black boxes. But once trained, many models --- especially in supervised learning --- can be expressed as nothing more than matrix multiplications and vector additions. This isn't just a theoretical convenience. It makes inference fast. Matrix operations are the backbone of modern computing hardware, optimized in GPUs, TPUs, and even low-power edge devices.

When we convert a trained model into a sequence of linear algebra steps, we can strip away unnecessary computation and reduce the entire prediction process to simple, fast operations. This is especially critical for serving models at scale, deploying to mobile or embedded environments, or optimizing inference pipelines.

Let's walk through some common models that can be rewritten as pure linear algebra. We also explain why this matters and how it helps us make predictions quickly in production environments.

## Article

Medium article: [Linear Algebra for Fast Inference](https://medium.com/@kylejones_47003/linearalgebrafastinference)

## How to run

```bash
uv sync
uv run python notebook.py
```

`notebook.py` (exported from `notebook.ipynb`) fits a logistic regression on the Iris data with scikit-learn. The article's other examples are in `article.md`.

## Caveats

- Large systems may require memory optimization.

## Disclaimer

Educational/demo code only. Not financial, safety, or engineering advice. Use at your own risk. Verify results independently before any production or operational use.

## License

MIT — see [LICENSE](LICENSE).