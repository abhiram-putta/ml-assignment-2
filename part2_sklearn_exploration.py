import numpy as np
import matplotlib.pyplot as plt
import warnings
from sklearn.exceptions import ConvergenceWarning
from sklearn.neural_network import MLPClassifier
from common import generate_spirals

warnings.filterwarnings("ignore", category=ConvergenceWarning)

X_train, y_train, X_test, y_test = generate_spirals(
    n_samples=600, noise=0.05, test_frac=0.2, seed=42
)

# first just run the logistic ones one by one into lists so we can inspect them
# (didn't want a giant nested dict right away)
shape_list = [(36,), (18, 18), (12, 12, 12), (6, 6, 6, 6, 6, 6)]
sig_models = []
sig_test_scores = []

for shp in shape_list:
    m_sig = MLPClassifier(
        hidden_layer_sizes=shp,
        activation="logistic",
        solver="adam",
        learning_rate_init=0.01,
        max_iter=1500,
        n_iter_no_change=1500,
        random_state=42,
        alpha = 1e-4,
    )
    m_sig.fit(X_train,y_train)
    sig_models.append(m_sig)

    tr_ok = (m_sig.predict(X_train)==y_train)
    te_ok = (m_sig.predict(X_test)==y_test)
    train_accuracy = 100.0*np.mean(tr_ok)
    test_accuracy = 100.0*np.mean(te_ok)
    sig_test_scores.append(test_accuracy)
    frob_val = np.linalg.norm(m_sig.coefs_[0],"fro")
    print(f"layers: {shp} | fn: logistic | train_accuracy: {train_accuracy:.2f} | test_accuracy: {test_accuracy:.2f} | loss: {m_sig.loss_:.4f} | first_layer_norm: {frob_val:.4f}")

# now do the exact same thing for relu
relu_models = []
relu_test_scores = []

for shp in shape_list:
    m_rel = MLPClassifier(
        hidden_layer_sizes=shp,
        activation="relu",
        solver="adam",
        learning_rate_init=0.01,
        max_iter=1500,
        n_iter_no_change=1500,
        random_state=42,
        alpha=1e-4,
    )
    m_rel.fit(X_train,y_train)
    relu_models.append(m_rel)

    tr_ok = (m_rel.predict(X_train)==y_train)
    te_ok = (m_rel.predict(X_test)==y_test)
    train_accuracy = 100.0*np.mean(tr_ok)
    test_accuracy = 100.0*np.mean(te_ok)
    relu_test_scores.append(test_accuracy)
    frob_val = np.linalg.norm(m_rel.coefs_[0],"fro")
    print(f"layers: {shp} | fn: relu | train_accuracy: {train_accuracy:.2f} | test_accuracy: {test_accuracy:.2f} | loss: {m_rel.loss_:.4f} | first_layer_norm: {frob_val:.4f}")

# build grid for contour plots
pad_amt = 0.3
x0_min, x0_max = X_train[:, 0].min()-pad_amt, X_train[:, 0].max()+pad_amt
x1_min, x1_max = X_train[:, 1].min()-pad_amt, X_train[:, 1].max()+pad_amt
gx, gy = np.meshgrid(np.linspace(x0_min, x0_max, 200), np.linspace(x1_min, x1_max, 200))
flat_coords = np.c_[gx.ravel(), gy.ravel()]

# split class 0 and class 1 points ahead of time
pts_zero = X_train[y_train==0]
pts_one = X_train[y_train==1]

fig, ax_grid = plt.subplots(4,2,figsize=(9, 14),sharex=True,sharey=True)
idx_r = 0
while idx_r < len(shape_list):
    shp = shape_list[idx_r]

    # left column = logistic
    left_ax = ax_grid[idx_r,0]
    p_sig = sig_models[idx_r].predict_proba(flat_coords)[:, 1].reshape(gx.shape)
    left_ax.contourf(gx,gy,p_sig,levels=25,cmap="RdBu",alpha=0.75)
    left_ax.contour(gx,gy,p_sig,levels=[0.5],colors="k",linewidths=1.2)
    left_ax.scatter(pts_zero[:, 0],pts_zero[:, 1],c="tab:blue",edgecolors="k",s=14)
    left_ax.scatter(pts_one[:, 0],pts_one[:, 1],c="tab:red",edgecolors="k",s=14)
    left_ax.set_title(str(shp)+" | logistic | test "+f"{sig_test_scores[idx_r]:.1f}%",fontsize=9)
    left_ax.set_xlim(x0_min,x0_max)
    left_ax.set_ylim(x1_min,x1_max)

    # right column = relu
    right_ax = ax_grid[idx_r,1]
    p_rel = relu_models[idx_r].predict_proba(flat_coords)[:, 1].reshape(gx.shape)
    right_ax.contourf(gx,gy,p_rel,levels=25,cmap="RdBu",alpha=0.75)
    right_ax.contour(gx,gy,p_rel,levels=[0.5],colors="k",linewidths=1.2)
    right_ax.scatter(pts_zero[:, 0],pts_zero[:, 1],c="tab:blue",edgecolors="k",s=14)
    right_ax.scatter(pts_one[:, 0],pts_one[:, 1],c="tab:red",edgecolors="k",s=14)
    right_ax.set_title(str(shp)+" | relu | test "+f"{relu_test_scores[idx_r]:.1f}%",fontsize=9)
    right_ax.set_xlim(x0_min,x0_max)
    right_ax.set_ylim(x1_min,x1_max)

    idx_r+=1

plt.tight_layout()
plt.savefig("part2_depth_vs_width.png",dpi=150)
plt.close(fig)

# 6-layer network is the last one in shape_list (index 3)
curve_sig = sig_models[3].loss_curve_
curve_rel = relu_models[3].loss_curve_

plt.figure(figsize=(7, 4.5))
plt.plot(np.arange(1, len(curve_sig)+1), curve_sig, label="logistic")
plt.plot(np.arange(1, len(curve_rel)+1), curve_rel, label="relu")
plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.title("Loss curves - (6, 6, 6, 6, 6, 6)")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("part2_loss_curves.png",dpi=150)
plt.close()

# width sweep
print()
widths = [2,4,16,64]
for act_name in ["logistic","relu"]:
    for w in widths:
        blob_net = MLPClassifier(
            hidden_layer_sizes=(w, w),
            activation=act_name,
            solver="adam",
            learning_rate_init=0.01,
            max_iter=1500,
            n_iter_no_change=1500,
            random_state=42,
            alpha=1e-4,
        )
        blob_net.fit(X_train,y_train)
        p_count = 0
        for w_mat in blob_net.coefs_:
            p_count+=w_mat.size
        for b_vec in blob_net.intercepts_:
            p_count+=b_vec.size

        train_accuracy=100.0*np.mean(blob_net.predict(X_train)==y_train)
        test_accuracy=100.0*np.mean(blob_net.predict(X_test)==y_test)
        print(act_name,f"({w},{w}) params={p_count}: train={train_accuracy:.2f}%,test={test_accuracy:.2f}%")

# snapshots at different epochs for (16,16)
snap_epochs = [1, 25, 100, 300, 1000]
fig, ax_grid = plt.subplots(2, 5, figsize=(16, 6.5), sharex=True, sharey=True)
possible_labels = np.array([0, 1])

for r_idx, act_name in enumerate(["logistic","relu"]):
    for c_idx, ep_goal in enumerate(snap_epochs):
        baby_net = MLPClassifier(
            hidden_layer_sizes=(16, 16),
            activation=act_name,
            solver="adam",
            learning_rate_init=0.01,
            random_state=42,
            alpha=1e-4,
        )
        tick = 0
        while tick < ep_goal:
            baby_net.partial_fit(X_train, y_train, classes=possible_labels)
            tick+=1

        sub_ax = ax_grid[r_idx, c_idx]
        p_snap = baby_net.predict_proba(flat_coords)[:, 1].reshape(gx.shape)
        sub_ax.contourf(gx,gy,p_snap,levels=25,cmap="RdBu",alpha=0.75)
        sub_ax.contour(gx,gy,p_snap,levels=[0.5],colors="k",linewidths=1.2)
        sub_ax.scatter(pts_zero[:, 0],pts_zero[:, 1],c="tab:blue",edgecolors="k",s=14)
        sub_ax.scatter(pts_one[:, 0],pts_one[:, 1],c="tab:red",edgecolors="k",s=14)
        sub_ax.set_title(act_name+" | (16,16) | ep="+str(ep_goal),fontsize=9)
        sub_ax.set_xlim(x0_min,x0_max)
        sub_ax.set_ylim(x1_min,x1_max)

plt.tight_layout()
plt.savefig("part2_boundary_evolution.png", dpi=150)
plt.close(fig)
print("Done.")