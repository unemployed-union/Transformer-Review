from data_strcucture import read_csv, split_dataset, fit_normalizer, transform, window_dataset
from torch.utils.data import TensorDataset, DataLoader
from model import Transformer
from torch import nn
import torch
import math
import copy

def main():
    NUM_EPOCH = 30

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    csv = read_csv('./data/ETTm1.csv')
    train, val, test = split_dataset(csv)
    mean, std = fit_normalizer(train)
    train, val, test = transform(train, mean, std), transform(
        val, mean, std), transform(test, mean, std)

    train_x, train_y = window_dataset(train)
    val_x, val_y = window_dataset(val)
    test_x, test_y = window_dataset(test)

    train_dataset = TensorDataset(train_x, train_y)
    val_dataset = TensorDataset(val_x, val_y)
    test_dataset = TensorDataset(test_x, test_y)

    # 학습은 보통 샘플 순서를 섞어 주는게 SGD 계열 최적화에 도움이 되므로 Shuffle 사용
    # 이미 만들어진 샘플의 순서를 섞는 것이므로 시계열 데이터가 꼬이지 않음
    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    # 이외의 다른 데이터들은 shuffle 실익이 없으므로 미사용
    val_loader = DataLoader(val_dataset, batch_size=32, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

    model = Transformer().to(device)

    batch_x, batch_y = next(iter(train_loader))
    batch_x = batch_x.to(device)
    batch_y = batch_y.to(device)
    pred = model(batch_x)

    print('1단계 : Foward Shape 확인')
    print('batch_x의 shape : {0}'.format(batch_x.shape))
    print('batch_y의 shape : {0}'.format(batch_y.shape))
    print('model의 Shape : {0}'.format(pred.shape))
    print('\n')
    print('2단계 : Loss 계산 확인')

    criterion = nn.MSELoss()
    loss = criterion(pred, batch_y)

    print('Loss : {0}'.format(loss))
    print('\n')

    print('학습 실행...')

    optimizer = torch.optim.AdamW(model.parameters())

    best_val_loss = math.inf

    for epoch in range(NUM_EPOCH):
        model.train()
        train_loss, val_loss = 0, 0

        # 학습 실행
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            pred = model(batch_x)
            loss = criterion(pred, batch_y)

            train_loss += loss.item()

            loss.backward()
            optimizer.step()

        model.eval()

        # Validation 실행
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)

                pred = model(batch_x)
                loss = criterion(pred, batch_y)

                val_loss += loss.item()

        avg_val_loss = val_loss / len(val_loader)
        
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_model = copy.deepcopy(model.state_dict())

        print('[Epoch #{0}] train_loss : {1}, val_loss : {2}'.format(
            epoch, train_loss / len(train_loader), val_loss / len(val_loader)))
        
    print('테스트 중...')
    # Test 실행

    test_loss = 0
    baseline_test_loss = 0

    model.load_state_dict(best_model)
    model.eval()

    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            pred = model(batch_x)
            loss = criterion(pred, batch_y)

            last_ot = batch_x[:, -1, -1]
            baseline_pred = last_ot.unsqueeze(1)
            baseline_pred = baseline_pred.expand(-1, 24)

            test_loss += loss.item()
            baseline_loss = criterion(baseline_pred, batch_y)

            baseline_test_loss += baseline_loss.item()

    print('Final - loss : {0}, base_loss : {1}'.format(test_loss / len(test_loader), baseline_test_loss / len(test_loader)))


if __name__ == '__main__':
    main()
