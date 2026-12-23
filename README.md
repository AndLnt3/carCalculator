# carCalculator
this is a research project that calculates price of cars and i asked myself what happens if i test it with different neuron numbers.

<img width="717" height="200" alt="Screenshot 2026-12-23 205359" src="https://github.com/user-attachments/assets/12415b2b-b7c9-43f1-9dfc-c2ce16f71621" />
u can change neuron No on lines:
W1, b1 = rng.normal(size=(X.shape[1], 64)) * 0.4, np.zeros((1, 64))
W2, b2 = rng.normal(size=(64, 1)) * 0.25, np.zeros((1, 1))
where is 64 you can put whatever neuron No you want.
