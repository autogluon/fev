import datasets
import numpy as np

import fev


class TimeH2OModel(fev.ForecastingModel):
    """TimeH2O model from https://pypi.org/project/h2ofm/.

    timeh2o-v1.5 forecasts the targets of an item jointly, reading its known dynamic covariates, or its past-only ones
    when it has no known ones (detected public holidays count as known). Static covariates are not used. Cross learning
    and holiday detection only pool items whose forecasts start at the same time; h2ofm separates the others itself.
    The model emits quantiles only, so the point forecast is the median.
    """

    model_name = "timeh2o-v1.5"
    trained_on_datasets = []

    def __init__(
        self,
        device: str = "auto",
        batch_size: int = 128,
        context_length: int | None = None,
        clip_nonnegative: bool = True,
        snap_integer: bool = True,
        flip_equivariant: bool = False,
        cross_learning: bool = True,
        detect_holidays: bool = True,
    ):
        super().__init__()
        self.device = device
        self.batch_size = batch_size
        self.context_length = context_length
        self.clip_nonnegative = clip_nonnegative
        self.snap_integer = snap_integer
        self.flip_equivariant = flip_equivariant
        self.cross_learning = cross_learning
        self.detect_holidays = detect_holidays
        self._model = None

    def _load_model(self):
        if self._model is None:
            from h2ofm import TimeH2O

            self._model = TimeH2O.from_pretrained(
                "h2oai/timeh2o-v1.5",
                revision="23404db1ce59af4729600d66df23b2cc8ae29f89",
                device=self.device,
                batch_size=self.batch_size,
                show_warnings=False,
            )
        return self._model

    def _fit_predict(self, task: fev.Task) -> list[datasets.DatasetDict]:
        model = self._load_model()
        predictions_per_window = []
        for window in task.iter_windows():
            past_df, future_df, _ = fev.convert_input_data(window, adapter="pandas")
            target_columns = window.target_columns
            keys = [window.id_column, window.timestamp_column]
            # A horizon frame marks its covariates as known; without any, all covariates are past-only.
            horizon = future_df[keys + window.known_dynamic_columns] if window.known_dynamic_columns else window.horizon

            with self._record_inference_time():
                forecast = model.forecast_df(
                    past_df,
                    horizon=horizon,
                    target=target_columns,
                    id_column=window.id_column,
                    time_column=window.timestamp_column,
                    quantile_levels=task.quantile_levels,
                    context_length=self.context_length,
                    clip_nonnegative=self.clip_nonnegative,
                    snap_integer=self.snap_integer,
                    flip_equivariant=self.flip_equivariant,
                    cross_learning=self.cross_learning,
                    detect_holidays=self.detect_holidays,
                )

            item_ids = past_df[window.id_column].drop_duplicates().to_numpy()
            predictions = {}
            for col in target_columns:
                rows = forecast[forecast["target_name"] == col]
                if not np.array_equal(rows[window.id_column].to_numpy(), np.repeat(item_ids, window.horizon)):
                    raise RuntimeError(f"Forecast rows of {col!r} are not in the order of the input items")
                predictions[col] = datasets.Dataset.from_dict(
                    {
                        name: rows[name].to_numpy().reshape(len(item_ids), window.horizon)
                        for name in ["predictions", *map(str, task.quantile_levels)]
                    }
                )
            predictions_per_window.append(datasets.DatasetDict(predictions))
        return predictions_per_window
