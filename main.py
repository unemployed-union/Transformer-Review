from data_strcucture import read_csv, split_dataset, fit_normalizer, transform, window_dataset
from torch.utils.data import TensorDataset, DataLoader


def main():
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

if __name__ == '__main__':
    main()
