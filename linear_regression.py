import numpy as np
def gradient_descent_1d(func, derivative_func, x_start, learning_rate=0.1, n_iterations=100):
    x=x_start
    x_history=[]
    loss_history=[]
    x_history.append(x)
    loss_history.append(func(x))
    for i in range(n_iterations):
        derivative=derivative_func(x)
        x=x-learning_rate*derivative
        x_history.append(x)
        loss_history.append(func(x))
    return {"x_optimal":x,"final_loss":loss_history[-1],"x_history":x_history,"loss_history":loss_history,"n_iterations":n_iterations}

def gradient_descent(func,gradient_func,point_start,learning_rate=0.1,n_iterations=100):
    point_start=np.asarray(point_start,dtype=float)
    point_history=[]
    loss_history=[]
    point_history.append(point_start.copy())
    loss_history.append(func(point_start.copy()))
    for i in range(n_iterations):
        gradient=gradient_func(point_start)
        point_start=point_start-learning_rate*gradient
        point_history.append(point_start)
        loss_history.append(func(point_start))
    return {"optimal_point":point_start,"final_loss":loss_history[-1],"point_history":point_history,"loss_history":loss_history,"n_iterations":n_iterations}

def linear_regression_loss(params,X,y):
    weight=params[0]
    bias=params[1]
    y_pred=X*weight+bias
    errors=y_pred-y
    mse=np.mean(np.square(errors))
    return mse

def linear_regression_gradient(params,X,y):
    weight=params[0]
    bias=params[1]
    y_pred=X*weight+bias
    errors=y_pred-y
    dw=2*np.mean(errors*X)
    db=2*np.mean(errors)
    gradient=np.array([dw,db])
    return gradient

def train_linear_regression(X,y,learning_rate=0.01,n_iterations=2000):
    X=np.asarray(X,dtype=float)
    y=np.asarray(y,dtype=float)
    initial_params=np.array([0.0,0.0])
    def loss_func(params):
        return linear_regression_loss(params,X,y)
    def gradient_func(params):
        return linear_regression_gradient(params,X,y)
    gradient_desc=gradient_descent(loss_func,gradient_func,initial_params,learning_rate,n_iterations)
    optimal_point=gradient_desc["optimal_point"]
    results={"weight":optimal_point[0],"bias":optimal_point[1],"initial_loss":gradient_desc["loss_history"][0],"final_loss":gradient_desc["final_loss"],"loss_history":gradient_desc["loss_history"],"parameter_history":gradient_desc["point_history"],"n_iterations":n_iterations}
    return results
