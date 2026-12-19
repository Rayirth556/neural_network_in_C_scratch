#include <stdio.h>
#include <math.h>

double dot_product(const double x[], const double w[], int n) {
    double sum = 0.0;
    for(int i = 0; i < n; i++) {
        sum += w[i] * x[i];
    }
    return sum;
}

double weighted_sum(double x[], double w[], double b, int n) {
    double product = dot_product(w,x,n);
    double z = product + b;
    return z;
}

double sigmoid(double z) {
    double a = 1.0 / (1.0 + exp(-z));
    return a;
}

double forward_propagation(double x[], double w[], double b, int n) {
    double z = weighted_sum(x,w,b, n);
    double sigmoid_z = sigmoid(z);
    return sigmoid_z;
}

double loss_function(double y_prediction, double y_expected) {
    double diff = (y_prediction - y_expected);
    double l = diff * diff;
    return l;
}

double loss_derivative(double y_prediction, double y_expected) {
    return 2 * (y_prediction - y_expected);
}

double sigmoid_derivative(double y_prediction) {
    return y_prediction*(1.0-y_prediction);
}

void backpropagation(double x[], double y_prediction, double y_expected, double *dL_dw, double *dL_db, int n) {
    double dL_da = loss_derivative(y_prediction, y_expected);
    double da_dz = sigmoid_derivative(y_prediction);

    double dL_dz = dL_da * da_dz;
    for(int i = 0; i < n; i++) {
        dL_dw[i] = dL_dz * x[i];
    }
    *dL_db = dL_dz * 1.0;
}

void gradient_descent(double *w, double *b, double dL_dw[], double dL_db, double learning_rate, int n) {
    for(int i = 0; i < n; i++) {
        w[i] = w[i] - learning_rate * dL_dw[i];
    }
    *b = *b - learning_rate * dL_db;
}

int main(void) {
    int n_samples = 6;
    int n_features = 2;

    double x[6][2] = {
        {0.1, 0.2},
        {0.2, 0.4},
        {0.4, 0.3},
        {0.7, 0.8},
        {0.8, 0.6},
        {0.9, 0.9}
    };

    double w[] = {0.5, -0.3};
    double b = 0.1;
    double y_expected[] = {0, 0, 0, 1, 1, 1};

    double dL_dw[2];
    double dL_db;
    double learning_rate = 1.0;

    double initial_loss = 0.0;

    for (int i = 0; i < n_samples; i++) {
        double y_prediction =
            forward_propagation(x[i], w, b, n_features);

        initial_loss += loss_function(y_prediction, y_expected[i]);
    }

    initial_loss /= n_samples;

    // Training
    for (int epoch = 0; epoch < 100; epoch++) {
        for (int i = 0; i < n_samples; i++) {
            double y_prediction =
                forward_propagation(x[i], w, b, n_features);

            backpropagation(x[i], y_prediction, y_expected[i], dL_dw, &dL_db, n_features);
            gradient_descent(w, &b, dL_dw, dL_db, learning_rate, n_features);
        }
    }

    // Final evaluation
    double final_loss = 0.0;

    for (int i = 0; i < n_samples; i++) {
        double y_prediction_new =
            forward_propagation(x[i], w, b, n_features);

        final_loss += loss_function(y_prediction_new, y_expected[i]);

        printf("Sample %d: Expected: %.0f, Prediction: %f\n", i + 1, y_expected[i], y_prediction_new);
    }

    final_loss /= n_samples;

    printf("\nInitial loss: %f\n", initial_loss);
    printf("Final loss: %f\n", final_loss);

    printf("\nUpdated weights:\n");

    for (int i = 0; i < n_features; i++) {
        printf("%f ", w[i]);
    }

    printf("\nUpdated bias: %f\n", b);

    return 0;
}