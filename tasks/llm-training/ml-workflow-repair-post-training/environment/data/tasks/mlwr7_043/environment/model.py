def train(*, lr, max_depth):
    from sklearn.datasets import load_wine
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import train_test_split
    x,y=load_wine(return_X_y=True)
    a,b,c,d=train_test_split(x,y,test_size=0.3,random_state=19,stratify=y)
    clf=HistGradientBoostingClassifier(learning_rate=lr,max_depth=max_depth,random_state=13,max_iter=25)
    clf.fit(a,c)
    return {'val_acc': round(float(clf.score(b,d)), 6)}
