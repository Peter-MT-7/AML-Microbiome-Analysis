"""Model definitions (FNN, logistic regression, random forest, XGBoost)."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

from machine_learning.seeding import get_tf, set_global_seed


def balanced_class_weight(y):
    n, pos = len(y), int(y.sum())
    return {0: n / (2.0 * (n - pos)), 1: n / (2.0 * pos)}


def build_fnn(n_features, neuron_num, layer_num, lr):
    _, keras = get_tf()
    model = keras.Sequential([keras.Input(shape=(n_features,))])
    for _ in range(layer_num):
        model.add(keras.layers.Dense(neuron_num, activation="relu"))
    model.add(keras.layers.Dense(1, activation="sigmoid"))
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=lr), loss="binary_crossentropy")
    return model


def fit_predict(name, X_tr, y_tr, X_te, params, seed):
    if name == "fnn":
        tf, keras = get_tf()
        tf.keras.backend.clear_session()
        set_global_seed(seed)
        model = build_fnn(X_tr.shape[1], params["neuron_num"], params["layer_num"],
                          params["learning_rate"])
        callbacks, val, X_fit, y_fit = [], None, X_tr, y_tr
        if params["inner_val_frac"] > 0:
            X_fit, X_iv, y_fit, y_iv = train_test_split(
                X_tr, y_tr, test_size=params["inner_val_frac"], stratify=y_tr, random_state=seed)
            val = (X_iv, y_iv)
            callbacks = [keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=10)]
        model.fit(X_fit, y_fit, epochs=params["nb_epoch"], batch_size=params["batch_size"],
                  class_weight=balanced_class_weight(y_fit), validation_data=val,
                  callbacks=callbacks, shuffle=True, verbose=0)
        return model.predict(X_te, verbose=0).ravel(), model
    if name == "logistic":
        clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    elif name == "rf":
        clf = RandomForestClassifier(n_estimators=500, class_weight="balanced",
                                     random_state=seed, n_jobs=params["n_jobs"])
    elif name == "xgb":
        if XGBClassifier is None:
            raise ImportError("xgboost is not installed")
        pos = max(int(y_tr.sum()), 1)
        clf = XGBClassifier(n_estimators=500, max_depth=4, learning_rate=0.05, subsample=0.8,
                            colsample_bytree=0.8, eval_metric="logloss", random_state=seed,
                            n_jobs=params["n_jobs"], scale_pos_weight=(len(y_tr) - pos) / pos)
    else:
        raise ValueError(f"Unknown model '{name}'")
    clf.fit(X_tr, y_tr)
    return clf.predict_proba(X_te)[:, 1], clf
