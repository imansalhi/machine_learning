import torch
from torch import nn

# داده‌های آموزشی: y = 2x + 1
x = torch.tensor([[0.0], [1.0], [2.0], [3.0]])
y = torch.tensor([[1.0], [3.0], [5.0], [7.0]])

# یک مدل خطی: خروجی = وزن × ورودی + بایاس
model = nn.Linear(1, 1)
loss_fn = nn.MSELoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01)

for step in range(1000):
    prediction = model(x)
    loss = loss_fn(prediction, y)
    if step % 20 ==0: print(f"{step} >>>>>>>>>> prediction:{prediction} for : {y} loss:{loss.item():.10f}")
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# with torch.no_grad():
#     print("prediction for x=4:", model(torch.tensor([[4.0]])).item())
#     print("weight:", model.weight.item())
#     print("bias:", model.bias.item())
