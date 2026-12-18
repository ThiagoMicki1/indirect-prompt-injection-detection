# Use course-taught text classifiers for indirect prompt-injection detection

Status: accepted. The project will train TF-IDF logistic-regression and linear-SVM classifiers on the deepset prompt-injections dataset and evaluate transfer to matched clean and injected contexts from BIPIA. This ties the emerging LLM-security topic to methods taught in Lectures 4 and 5, requires no paid model API or GPU, and tests generalization on a distinct benchmark. The evaluation concerns text detection only; it will not claim to measure or prevent live agent behavior.
