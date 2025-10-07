from typing import List, Tuple, Dict, Any, Optional


def evaluate_model(y_true, y_pred) -> Dict[str, float]:
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
    metrics = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred),
        'recall': recall_score(y_true, y_pred),
        'f1_score': f1_score(y_true, y_pred),
        'roc_auc': roc_auc_score(y_true, y_pred)
    }
    return metrics


def evaluate_predictions(y_true, y_pred, y_scores=None) -> Dict[str, float]:
    """Return a consistent metrics dict; if y_scores provided, use it for ROC-AUC."""
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
    result = {
        'accuracy': accuracy_score(y_true, y_pred),
        'precision': precision_score(y_true, y_pred),
        'recall': recall_score(y_true, y_pred),
        'f1_score': f1_score(y_true, y_pred),
    }
    if y_scores is not None:
        try:
            result['roc_auc'] = roc_auc_score(y_true, y_scores)
        except Exception:
            result['roc_auc'] = roc_auc_score(y_true, y_pred)
    else:
        result['roc_auc'] = roc_auc_score(y_true, y_pred)
    return result


def get_scores_from_estimator(estimator, X):
    """Get positive-class scores from estimator using predict_proba or decision_function."""
    try:
        proba = estimator.predict_proba(X)
        return proba[:, 1]
    except Exception:
        try:
            scores = estimator.decision_function(X)
            return scores
        except Exception:
            preds = estimator.predict(X)
            return preds


def cross_val_metrics(estimator, X, y, cv=5) -> Dict[str, float]:
    from sklearn.model_selection import cross_validate
    scoring = {
        'accuracy': 'accuracy',
        'precision': 'precision',
        'recall': 'recall',
        'f1': 'f1',
        'roc_auc': 'roc_auc',
    }
    cvres = cross_validate(estimator, X, y, cv=cv, scoring=scoring, return_train_score=False)
    summary = {k: float(cvres[f'test_{k}'].mean()) for k in ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']}
    return summary


def feature_importance(estimator, feature_names: List[str]) -> List[Tuple[str, float]]:
    """Extract feature importance/coefs when available; returns list of (name, importance)."""
    import numpy as np
    importances = None
    try:
        # Tree-based models
        if hasattr(estimator, 'feature_importances_'):
            importances = estimator.feature_importances_
        # Linear models
        elif hasattr(estimator, 'coef_'):
            coef = estimator.coef_
            if hasattr(coef, 'toarray'):
                coef = coef.toarray()
            if getattr(coef, 'ndim', 1) > 1:
                coef = coef[0]
            importances = np.abs(coef)
    except Exception:
        pass

    if importances is None:
        return []

    pairs = list(zip(feature_names, importances))
    pairs.sort(key=lambda x: x[1], reverse=True)
    return pairs


def plot_confusion_matrix(y_true, y_pred, labels):
    from sklearn.metrics import confusion_matrix
    import seaborn as sns
    import matplotlib.pyplot as plt
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.title('Confusion Matrix')
    plt.show()


def plot_roc_curve(y_true, y_scores):
    from sklearn.metrics import roc_curve, auc
    import matplotlib.pyplot as plt
    fpr, tpr, _ = roc_curve(y_true, y_scores)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='blue', lw=2, label='ROC curve (area = %0.2f)' % roc_auc)
    plt.plot([0, 1], [0, 1], color='red', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc='lower right')
    plt.show()
