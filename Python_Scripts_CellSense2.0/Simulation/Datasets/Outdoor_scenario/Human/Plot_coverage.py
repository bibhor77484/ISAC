import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import patheffects

plt.rcParams.update({"font.size": 40})

f_c = 3.6192e9
c = 299792458

# Example data: a 10 x 9 grid, coordinates in one array, values in another
x_target = np.arange(-40.5, -0.5, 1)
y_target = np.arange(0, 25, 1)
X, Y = np.meshgrid(x_target, y_target) # Creating a grid around the BS and UEs for target locations
xy_target = np.column_stack([X.ravel(), Y.ravel()])
K = len(xy_target)

rx_locations = np.array([-20, 0, 1]) 
tx_locations = np.array([[-20, 20, 1], [-30, 17.32, 1], [-37.32, 10, 1], [-10, 17.32, 1], [-2.68, 10, 1]])
values = np.zeros(K)

for n_tx in range(0, len(tx_locations)):

    obj_params = np.load('/home/bkumar2/Documents/Research/ISAC/Python_Scripts_CellSense2.0/Simulation/Datasets/Outdoor_scenario/Human/Tx_' + str(n_tx) + '/obj_params.npy')

    for k in range(0, K):
        if (np.abs(xy_target[k, 0] - tx_locations[n_tx, 0]) <= 1) and (np.abs(xy_target[k, 1] - tx_locations[n_tx, 1]) <= 1):
            obj_params[k, :] = np.zeros([1, 5])

        if (np.abs(xy_target[k, 0] - rx_locations[0]) <= 1) and (np.abs(xy_target[k, 1] - rx_locations[1]) <= 1):
            obj_params[k, :] = np.zeros([1, 5])

    np.save('/home/bkumar2/Documents/Research/ISAC/Python_Scripts_CellSense2.0/Simulation/Datasets/Outdoor_scenario/Human/Tx_' + str(n_tx) + '/obj_params.npy', obj_params)

    values = values + obj_params[:, 3]

values = 10*np.log10((values+1e-15)/(1e12*(c/(4*np.pi*20*f_c))**2))
# Recover the unique x and y positions, and each point's cell index
x_unique, x_idx = np.unique(xy_target[:, 0], return_inverse=True)
y_unique, y_idx = np.unique(xy_target[:, 1], return_inverse=True)

# Fill the grid (rows = y, columns = x)
grid = np.full((len(y_unique), len(x_unique)), np.nan)
grid[y_idx, x_idx] = values

# White at -25 dB -> dark blue at 0 dB; anything below -25 dB is grey
cmap = LinearSegmentedColormap.from_list("white_blue", ["white", "#08306b"])
cmap.set_under("white")

plt.imshow(
    grid,
    origin="lower",                      # y increases upward
    cmap=cmap,
    vmin=-25,                            # values below this are drawn grey
    vmax=0,                              # darkest blue at 0 dB
    extent=[x_unique[0] - 0.5, x_unique[-1] + 0.5,
            y_unique[0] - 0.5, y_unique[-1] + 0.5],   # centers each block on its coordinate
    interpolation="nearest",             # crisp blocks, no smoothing
    aspect="equal",
)
plt.colorbar(label="Signal power w.r.t. LoS (dB)", extend="min")  # grey tip marks < -25 dB

# Links from each UE (transmitter) to the gNB (receiver)
for tx in tx_locations:
    plt.plot([tx[0], rx_locations[0]], [tx[1], rx_locations[1]],
             color="black", linewidth=3, linestyle="--", zorder=2)

# Markers (plt.plot, not scatter, so the colorbar keeps using the heatmap)
plt.plot(tx_locations[:, 0], tx_locations[:, 1], linestyle="none",
         marker="o", markersize=30, markerfacecolor="red",
         markeredgecolor="black", markeredgewidth=3, zorder=3)
plt.plot(rx_locations[0], rx_locations[1], linestyle="none",
         marker="^", markersize=40, markerfacecolor="gold",
         markeredgecolor="black", markeredgewidth=3, zorder=3)

# Labels with a white outline so they stay readable over the heatmap
outline = [patheffects.withStroke(linewidth=6, foreground="white")]
for i, tx in enumerate(tx_locations):
    plt.text(tx[0], tx[1] + 1.5, f"UE-{i + 1}", fontsize=40, fontweight="bold",
             ha="center", va="bottom", path_effects=outline, zorder=4)
plt.text(rx_locations[0], rx_locations[1] + 1.5, "gNB", fontsize=40, fontweight="bold",
         ha="center", va="bottom", path_effects=outline, zorder=4)

plt.xlabel("X (meters)")
plt.ylabel("Y (meters)")
plt.show()

print(len(values[values > -15]))