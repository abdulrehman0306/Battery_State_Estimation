"""A small feedforward neural network that estimates SOC from measurements.

What the network sees at each moment (its "inputs" or "features"):
- the voltage, current and cell temperature right now;
- the average voltage and current over the last 10 s, 100 s and 1000 s.

The averages give the network a memory of what happened just before. The
voltage under load depends on the recent current (the RC voltages of the
circuit model), so a voltage on its own says little about the SOC; the
same voltage together with the recent current history says much more.
All averages look only backwards in time, so the network could run in a
BMS as the data arrives.

The network does not count charge and has no start value, so it cannot
get a wrong start, but it also cannot use coulomb counting.

Network: inputs -> 32 neurons -> 32 neurons -> 1 output (SOC / 100), with
a tanh bend after each hidden layer. It learns by adjusting its weights
to reduce the mean squared SOC error on the training cycles (Adam
optimiser). Training stops when the error on separate validation cycles
has not improved for a while, and the best weights are kept ("early
stopping"); this stops it from memorising the training cycles.
"""

import numpy as np
import torch

AVERAGE_WINDOWS_S = [10.0, 100.0, 1000.0]
FEATURE_NAMES = (["voltage_v", "current_a", "temperature_c"]
                 + [f"voltage_mean_{int(w)}s_v" for w in AVERAGE_WINDOWS_S]
                 + [f"current_mean_{int(w)}s_a" for w in AVERAGE_WINDOWS_S])
HIDDEN_NEURONS = 32


def causal_moving_average(time_s, values, window_s):
    """Average of values over the last window_s seconds, at every sample.

    Uses the running integral of the signal (trapezoid rule), so uneven
    sample spacing is handled. Near the start, where less than window_s
    of history exists, it averages over the history there is.
    """
    time_s = np.asarray(time_s, dtype=float)
    values = np.asarray(values, dtype=float)
    integral = np.concatenate(([0.0], np.cumsum(0.5 * (values[1:] + values[:-1]) * np.diff(time_s))))
    window_start_s = np.maximum(time_s - window_s, time_s[0])
    integral_at_start = np.interp(window_start_s, time_s, integral)
    length_s = time_s - window_start_s
    average = np.empty_like(values)
    has_history = length_s > 0
    average[has_history] = (integral[has_history] - integral_at_start[has_history]) / length_s[has_history]
    average[~has_history] = values[~has_history]
    return average


def make_features(time_s, voltage_v, current_a, temperature_c):
    """Network inputs for every sample, shape (samples, len(FEATURE_NAMES))."""
    columns = [voltage_v, current_a, temperature_c]
    columns += [causal_moving_average(time_s, voltage_v, window) for window in AVERAGE_WINDOWS_S]
    columns += [causal_moving_average(time_s, current_a, window) for window in AVERAGE_WINDOWS_S]
    return np.column_stack([np.asarray(column, dtype=float) for column in columns]).astype(np.float32)


class SocNetwork(torch.nn.Module):
    """Feedforward network with input scaling built in.

    The scaling (subtract the training mean, divide by the training
    standard deviation) puts all inputs on a similar scale, which helps
    the training. It is stored inside the network so it travels with it.
    """

    def __init__(self, feature_mean, feature_std):
        super().__init__()
        self.register_buffer("feature_mean", torch.as_tensor(feature_mean, dtype=torch.float32))
        self.register_buffer("feature_std", torch.as_tensor(feature_std, dtype=torch.float32))
        inputs = len(feature_mean)
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(inputs, HIDDEN_NEURONS), torch.nn.Tanh(),
            torch.nn.Linear(HIDDEN_NEURONS, HIDDEN_NEURONS), torch.nn.Tanh(),
            torch.nn.Linear(HIDDEN_NEURONS, 1),
        )

    def forward(self, features):
        scaled = (features - self.feature_mean) / self.feature_std
        return self.layers(scaled).squeeze(-1)


def train_network(train_features, train_soc_percent, validation_features, validation_soc_percent,
                  seed=0, max_epochs=300, patience=30, batch_size=512, learning_rate=1e-3):
    """Train a SocNetwork with early stopping on the validation data.

    Inputs: features from make_features, SOC targets in percent.
    Output: (network with the best validation weights, history DataFrame-ready dict)
    """
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    train_x = torch.as_tensor(train_features)
    train_y = torch.as_tensor(np.asarray(train_soc_percent, dtype=np.float32) / 100.0)
    validation_x = torch.as_tensor(validation_features)
    validation_y = torch.as_tensor(np.asarray(validation_soc_percent, dtype=np.float32) / 100.0)

    feature_std = train_features.std(axis=0)
    network = SocNetwork(train_features.mean(axis=0), np.where(feature_std > 0, feature_std, 1.0))
    optimiser = torch.optim.Adam(network.parameters(), lr=learning_rate)

    best_rmse, best_state, epochs_without_gain = np.inf, None, 0
    history = {"epoch": [], "train_rmse_percent": [], "validation_rmse_percent": []}
    for epoch in range(max_epochs):
        network.train()
        # The order of the training samples is shuffled every epoch. This
        # only changes the order in which the network sees them; the split
        # into training and validation cycles stays fixed.
        order = torch.randperm(len(train_x), generator=generator)
        squared_error_sum = 0.0
        for first in range(0, len(order), batch_size):
            batch = order[first:first + batch_size]
            optimiser.zero_grad()
            loss = torch.mean((network(train_x[batch]) - train_y[batch]) ** 2)
            loss.backward()
            optimiser.step()
            squared_error_sum += loss.item() * len(batch)
        train_rmse = 100.0 * np.sqrt(squared_error_sum / len(order))

        network.eval()
        with torch.no_grad():
            validation_rmse = 100.0 * torch.sqrt(torch.mean((network(validation_x) - validation_y) ** 2)).item()
        history["epoch"].append(epoch)
        history["train_rmse_percent"].append(train_rmse)
        history["validation_rmse_percent"].append(validation_rmse)

        if validation_rmse < best_rmse:
            best_rmse, epochs_without_gain = validation_rmse, 0
            best_state = {name: value.clone() for name, value in network.state_dict().items()}
        else:
            epochs_without_gain += 1
            if epochs_without_gain >= patience:
                break

    network.load_state_dict(best_state)
    network.eval()
    return network, history


def predict_soc_percent(network, features):
    """SOC estimate in percent for every row of features."""
    with torch.no_grad():
        return 100.0 * network(torch.as_tensor(features)).numpy().astype(float)


def load_network(path):
    """A SocNetwork with the weights saved by torch.save(network.state_dict())."""
    state = torch.load(path, weights_only=True)
    inputs = len(state["feature_mean"])
    network = SocNetwork(np.zeros(inputs), np.ones(inputs))
    network.load_state_dict(state)
    network.eval()
    return network
