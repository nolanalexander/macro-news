import pandas as pd
import numpy as np
from sklearn.metrics import confusion_matrix


def ppv(y_true, y_pred, labels=None):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=labels).ravel()
    return tp / (tp+fp) if (tp+fp) > 0 else np.nan

def npv(y_true, y_pred, labels=None):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=labels).ravel()
    return tn / (tn+fn) if (tn+fn) > 0 else np.nan

def min_ppv_npv(y_true, y_pred, labels=None):
    ppv_val = ppv(y_true, y_pred, labels=labels)
    npv_val = npv(y_true, y_pred, labels=labels)
    return min(ppv_val, npv_val) if not pd.isnull([ppv_val, npv_val]).any() else np.nan

def precision(y_true, y_pred, labels=None):
    return ppv(y_true, y_pred, labels=labels)

def recall(y_true, y_pred, labels=None):
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=labels).ravel()
    return tp / (tp + fn) if (tp + fn) > 0 else np.nan

def classif_metrics(y_pred : pd.Series, y_true : pd.Series, 
                    exclude_0_y_pred=True, exclude_0_y_true=True) -> pd.Series:
    y_pred, y_true = y_pred.copy(), y_true.copy()
    if len(y_pred.shape) > 1 and len(y_true.shape) > 1:
        y_pred = y_pred.values.flatten()
        y_true = y_true.values.flatten()
    y_pred_is_0_or_nan = np.isclose(y_pred, 0) | pd.isnull(y_pred)
    y_true_is_0_or_nan = np.isclose(y_true, 0) | pd.isnull(y_true)
    is_0_or_nan = (y_pred_is_0_or_nan | y_true_is_0_or_nan)
    y_true, y_pred = y_true[~is_0_or_nan].copy(), y_pred[~is_0_or_nan].copy()
    y_true, y_pred = pd.Categorical(y_true, [-1, 1]), pd.Categorical(y_pred, [-1, 1])
    
    if sum(~y_pred_is_0_or_nan) == 0:
        print('RuntimeWarning: y_pred is all nans and/or zeros')
    if sum(~y_true_is_0_or_nan) == 0:
        print('RuntimeWarning: y_true is all nans and/or zeros')
    if len(y_pred) > 0 and len(y_true) > 0:
        metrics = pd.Series({
            'Accuracy'    : (y_true == y_pred).mean(),
            'PPV'         : ppv(y_true, y_pred, labels=[-1, 1]),
            'NPV'         : npv(y_true, y_pred, labels=[-1, 1]),
            'Min_PPV_NPV' : min_ppv_npv(y_true, y_pred, labels=[-1, 1]),
            # 'Recall'      : recall(y_true, y_pred, labels=[-1, 1]),
            'Prop_Traded' : (~is_0_or_nan).mean(),
            'Prop_Long'   : (y_pred == 1).mean(),
            })
    else:
        metrics = pd.Series(np.nan, index=['Accuracy', 'PPV', 'NPV', 'Prop_Traded', 'Prop_Long'])
    return metrics
    
    
    