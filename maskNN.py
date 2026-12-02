import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from dcg_proxy import AdjacencyMaskedNet


def loss_fn(pred, y_true):
    """
    Generic loss function

    Parameters
    ----------
    -------
    loss: torch.Tensor
    """

    classification_loss = torch.sum(F.binary_cross_entropy_with_logits(pred, y_true))
    return classification_loss


# Define the network class
class predictiveNet(nn.Module):
    # Initialize the network layers
    def __init__(self, p):
        """p=params"""
        super(predictiveNet, self).__init__()
        torch.set_default_dtype(torch.float32)

        self.layers = nn.ModuleList()
        in_size = p["input_dim"]
        for out_size in p["layers"]:
            self.layers.append(nn.Linear(in_size, out_size))
            in_size = out_size

        self.layers.append(nn.Linear(out_size, p["merge_dim"]))
        if "base_rate" in p.keys():
            torch.nn.init.constant_(self.layers[-1].bias, p["base_rate"])

    # Define the forward pass
    def forward(self, x):

        for layer in self.layers:
            # Apply linear transformation and ReLU activation
            x = torch.relu(layer(x))

        return x


class maskedNet(nn.Module):
    # Initialize the network layers
    def __init__(self, p, Xtrain, feature_group_idx):
        """p=params"""
        super(maskedNet, self).__init__()
        torch.set_default_dtype(torch.float32)

        out_per_group = int(p["merge_dim"] / len(feature_group_idx))
        if p["merge_dim"] != out_per_group * len(feature_group_idx):
            p["merge_dim"] = out_per_group * len(feature_group_idx)
            print(f"merge dim changed to {p['merge_dim']}")

        flat_list = list(set([x for xs in feature_group_idx for x in xs]))

        A = torch.zeros(len(flat_list), p["merge_dim"])
        for i, gp in enumerate(feature_group_idx):
            for f in gp:
                A[f, i * out_per_group : (i * out_per_group + out_per_group)] = 1

        def net_f(input_dim, output_dim, init=None):
            return predictiveNet(p)

        self.net = AdjacencyMaskedNet(A, net_f).warm_start(Xtrain)

        self.merge_layer = nn.Linear(p["merge_dim"], p["output_size"])
        if "base_rate" in p.keys():
            torch.nn.init.constant_(self.merge_layer.bias, p["base_rate"])

    def forward(self, x):
        return self.merge_layer(self.net(x))


# self = lambda x: x
# train_X = X_train
# train_Y = Y_train
# val_X = X_val
# val_Y = Y_val
# dag_edges = feature_group_idx
# self = model
class maskNNTrainer:
    def __init__(self, train_X, train_y, val_X, val_Y, dag_edges, params=None):
        """Dag edges should be indices"""

        # Hyperparameters --
        params_default = {
            "layers": [32, 16, 8],
            "reg_l2": 0,
            "val_split": 0.2,
            "batch_size": 64,
            "epochs": 200,
            # "learning_rate": 1e-5,
            "learning_rate": 1e-3,
            # "momentum": 0.9,
            "regression": False,
        }
        if params is not None:
            for key, value in params.items():
                params_default[key] = value

        params = params_default

        self.batch_size = params["batch_size"]
        self.num_epochs = params["epochs"]
        # self.early_stopping_value = 15
        self.early_stopping_value = 10
        params["input_dim"] = train_X.shape[1]

        # ------------------
        self.device = "cpu"
        self.early_stopping = True
        self.print_every = 300

        self.dag_edges = dag_edges

        # self.structure_params = {}
        # self.Xs = {}
        self.train_losses = []
        self.val_losses = []

        # batch_train_y = self.array_to_batch(train_y, self.batch_size)
        # batch_val_y = self.array_to_batch(val_Y, self.batch_size)
        # self.batched_train_y = (
        #     torch.from_numpy(np.concatenate([batch_train_y, batch_val_y]))
        #     .to(torch.float32)
        #     .to(self.device)
        # )
        # total_train_batches = len(batch_train_y)
        # total_val_batches = len(batch_val_y)
        # self.train_batch_ids = list(range(total_train_batches))
        # self.val_batch_ids = [x + total_train_batches for x in range(total_val_batches)]

        ####
        self.batched_train_X = (
            torch.from_numpy(self.array_to_batch(train_X, self.batch_size))
            .to(torch.float32)
            .to(self.device)
        )
        self.batched_train_y = (
            torch.from_numpy(self.array_to_batch(train_y, self.batch_size))
            .to(torch.float32)
            .to(self.device)
        )
        self.batched_val_X = (
            torch.from_numpy(self.array_to_batch(val_X, self.batch_size))
            .to(torch.float32)
            .to(self.device)
        )
        self.batched_val_y = (
            torch.from_numpy(self.array_to_batch(val_Y, self.batch_size))
            .to(torch.float32)
            .to(self.device)
        )
        ####
        self.model = maskedNet(
            p=params,
            Xtrain=torch.from_numpy(train_X).to(dtype=torch.float32),
            feature_group_idx=dag_edges,
        )
        # self.optimizer = torch.optim.SGD(
        #     [
        #         {"params": self.model.input_layers.parameters(), "weight_decay": 0},
        #         {"params": self.model.merge_layer.parameters(), "weight_decay": 0},
        #         {
        #             "params": self.model.y0layers.parameters(),
        #             "weight_decay": params["reg_l2"],
        #         },
        #         {
        #             "params": self.model.y1layers.parameters(),
        #             "weight_decay": params["reg_l2"],
        #         },
        #     ],
        #     lr=params["learning_rate"],
        #     momentum=params["momentum"],
        #     nesterov=True,
        # )
        self.optimizer = torch.optim.Adam(
            [
                {
                    "params": self.model.parameters(),
                    "weight_decay": params["reg_l2"],
                },
            ],
            lr=params["learning_rate"],
        )

        self.scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer,
            factor=0.5,
            patience=5,
            eps=1e-8,
            cooldown=0,
            min_lr=0,
        )

        self.criterion = loss_fn
        if params["regression"]:
            self.criterion = torch.nn.MSELoss()

    @staticmethod
    def array_to_batch(data, batch_size):

        num_batches = np.floor(len(data) / batch_size)

        if len(data) % batch_size == 0:
            batches = np.array_split(data, num_batches)
        else:
            batches = np.array_split(data[: -(len(data) % batch_size)], num_batches)

        return np.array(batches)

    def train(self):
        self.model.train()
        self.best_val_loss = float("inf")
        best_state = copy.deepcopy(self.model.state_dict())
        loss_counter = 0
        for epoch in range(1, self.num_epochs + 1):
            losses = []
            # i= 0
            # aa =  zip(
            #     self.batched_train_X, self.batched_train_y
            # )
            # X_batch, y_batch = next(aa)
            for X_batch, y_batch in zip(self.batched_train_X, self.batched_train_y):
                # print(i)
                # i += 1
                self.optimizer.zero_grad()
                pred = self.model(X_batch)

                loss = self.criterion(pred, y_batch)
                loss.backward()
                losses.append(loss.item())
                self.optimizer.step()

            self.scheduler.step(np.mean(losses))
            self.train_losses.append(np.mean(losses))

            # Validation
            losses = []
            with torch.no_grad():
                for X_batch, y_batch in zip(self.batched_val_X, self.batched_val_y):
                    # self.optimizer.zero_grad()
                    y_pred = self.model(X_batch)

                    loss = self.criterion(y_pred, y_batch)
                    losses.append(loss.item())

            self.val_losses.append(np.mean(losses))

            # Save best model
            val_loss = self.val_losses[-1]
            if val_loss < self.best_val_loss:
                # keep the best weights in memory (no file in the cwd)
                best_state = copy.deepcopy(self.model.state_dict())
                self.best_val_loss = val_loss

            # Early stopping
            if self.early_stopping and epoch > 1:
                if self.val_losses[-1] > self.best_val_loss:

                    loss_counter += 1
                    if loss_counter == self.early_stopping_value:
                        break

                else:
                    loss_counter = 0

            if epoch % self.print_every == 0:
                print(
                    f"Epoch {epoch}, Train Loss: {self.train_losses[-1]}, , Val Loss: {self.val_losses[-1]}"
                )

        self.model.load_state_dict(best_state)

    def predict(self, test_X):
        self.model.eval()
        test_X = torch.from_numpy(test_X).to(torch.float32).to(self.device)
        y_test = self.model(test_X)
        return y_test.detach().numpy()

    # def predict(self, test_X):

    #     test_Xs = {}
    #     for i in range(len(self.dag_edges)):
    #         test_Xs[f"CG{i}"] = (
    #             torch.from_numpy(test_X[:, self.dag_edges[i]])
    #             .to(torch.float32)
    #             .to(self.device)
    #         )

    #     y_test = self.model(test_Xs)
    #     return y_test.detach().numpy()
