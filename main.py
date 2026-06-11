from sklearn.preprocessing import MinMaxScaler , StandardScaler

data = [
    [10],
    [2],
    [20],
    [30],
    [40],
    [50],
]

min_max_scaler = MinMaxScaler()
scaled_min_max = min_max_scaler.fit_transform(data)
print("Scaled Min Max: \n", scaled_min_max, "")

standard_scaler = StandardScaler()
scaled_standard = standard_scaler.fit_transform(data)
print("Scaled Standard: \n", scaled_standard, "")

