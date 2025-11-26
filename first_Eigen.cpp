#include <iostream>
#include <vector>
#include <string>
#include <cmath>
#include <numbers>
#include <Eigen/Dense>
#include <fstream>
#include <nlohmann/json.hpp>
#include <variant>
#include <opencv4/opencv2/opencv.hpp>
#include <random>


// Struct to hold the loss function and its derivative

struct Delta_Layer { // This struct represents the delta layer in the neural network.
	Eigen::MatrixXd matrix;
	Eigen::VectorXd vector;
};
struct Calc_Output_Layer { // This struct represents the output layer of the neural network.
	std::function<Eigen::VectorXd(const Eigen::VectorXd& input_vector, const Eigen::MatrixXd& output_matrix)> Calc_Forward_Pointer;
	std::function<Delta_Layer(const Eigen::VectorXd& input_output_layer, const Eigen::VectorXd& result_output_layer, const Eigen::VectorXd& target)> Calc_Backward_Pointer;
};
struct AF_lib_hidden_layer { // This struct represents the activation function library for hidden layers.
	void (*activation_ptr)(Eigen::VectorXd&);
	double (*activation_derivative_ptr)(const double);
};
struct AF_lib_output_layer { // This struct represents the activation function library for output layers with Jacobian as derivative.
	void (*activation_ptr)(Eigen::VectorXd&);
	Eigen::MatrixXd(*activation_derivative_ptr)(const Eigen::VectorXd&);
};
struct LossFunction { // This struct represents the loss function library.
	double (*loss_function_ptr)(const Eigen::VectorXd&, const Eigen::VectorXd&);
	Eigen::VectorXd(*loss_function_derivative_vector_ptr)(const Eigen::VectorXd&, const Eigen::VectorXd&);
};
struct image_data { // This struct represents the image data.
	int num_images;
	int height;
	int width;
	std::vector<Eigen::VectorXd> images;
};
struct label_data { // This struct represents the label data.
	int num_labels;
	std::string type;
	std::vector<std::string> label_classes; // This is a vector of classes, e.g. [0,1,2,3,4,5,6,7,8,9] for MNIST.
	std::vector<int> labels;
};

// Enum Classes:
// This enum class is used to specify the type of bias allowed in the neural network configuration.
enum class bias {
	none,
	bias_allowed,
	exclusively_with_bias
};
enum class LossType {
	Mean_Squared_Error,
	Binary_Cross_Entropy,
	Categorical_Cross_Entropy,
	COUNT
};
// This enum class is used to specify the type of activation function.
enum class ActivationType {
	// Activation functions with diagonal Jacobian
	sigmoid,
	tanh_act,
	identity,
	relu,
	leaky_relu,
	// Activation functions with non-diagonal Jacobian
	softmax,
	COUNT
};
// This enum class is used to specify the type of derivative of the activation functions.
enum class DerivativeType {
	NonDiagonal_Jacobian,
	Diagonal_Jacobian,
};


// Templates
template<DerivativeType D, LossType L, ActivationType A>
struct Calculations_Output_Layer; // Template for the derivative type of activation functions.


// The following code is used to serialize and deserialize Eigen matrices to and from JSON format using the nlohmann::json library.
namespace nlohmann {
	template <>
	struct adl_serializer<Eigen::MatrixXd> {
		static void to_json(json& j, const Eigen::MatrixXd& M) {
			j = nlohmann::json::array();
			for (int i = 0; i < M.rows(); ++i) {
				nlohmann::json row = nlohmann::json::array();
				for (int k = 0; k < M.cols(); ++k) {
					row.push_back(M(i, k));
				}
				j.push_back(row);
			}// specifies how Eigen::MatriXd is converted into a nlohmann::json::array()
		}

		static void from_json(const json& j, Eigen::MatrixXd& M) {
			const int rows = j.size();
			const int cols = j.at(0).size();

			M.resize(rows, cols);
			for (int i = 0; i < rows; ++i) {
				for (int k = 0; k < cols; ++k) {
					M(i, k) = j.at(i).at(k).get<double>();
				}
			}
		}// specifies how nlohmann::json is converted back into a Eigen::MatriXd
	};
	template <>
	struct adl_serializer<Eigen::VectorXd> {
		static void to_json(json& j, const Eigen::VectorXd& V) {
			j = nlohmann::json::array();
			for (int i = 0; i < V.rows(); ++i) {
				nlohmann::json row = nlohmann::json::array();
				row.push_back(V(i));
				j.push_back(row);
			}// specifies how Eigen::MatriXd is converted into a nlohmann::json::array()
		}

		static void from_json(const json& j, Eigen::VectorXd& V) {
			const auto rows = j.size();

			V.resize(rows);
			for (int i = 0; i < rows; ++i) {
				V(i) = j.at(i).at(0).get<double>();
			}
		}// specifies how nlohmann::json is converted back into an Eigen::MatriXd
	};
}

//Constants
const double epsilon = 1e-8; // Small constant to prevent division by zero

// Definition Initialization Functions
// He normal initialization (for ReLU and LeakyReLU)
void init_he_normal(Eigen::MatrixXd& weights) {
	int fan_in = weights.cols();
	std::default_random_engine gen;
	std::normal_distribution<double> dist(0.0, std::sqrt(2.0 / fan_in));
	for (int i=0; i < weights.rows(); i++)
		for (int j=0;j<weights.cols(); j++)
			weights(i,j) = dist(gen);
}

// Xavier Glorot normal (for tanh, sigmoid, identity)
void init_glorot_normal(Eigen::MatrixXd& weights) {
	int fan_in = weights.cols();
	int fan_out = weights.rows();
	double stddev = std::sqrt(2.0 / (fan_in + fan_out));
	std::default_random_engine gen;
	std::normal_distribution<double> dist(0.0, stddev);
	for (int i = 0; i < weights.rows(); i++)
		for (int j = 0; j < weights.cols(); j++)
			weights(i, j) = dist(gen);
}

// Xavier Glorot uniform (especially for softmax output layers)
void init_glorot_uniform(Eigen::MatrixXd& weights) {
	int fan_in = weights.cols();
	int fan_out = weights.rows();
	double limit = std::sqrt(6.0 / (fan_in + fan_out));
	std::default_random_engine gen;
	std::uniform_real_distribution<double> dist(-limit, limit);
	for (int i = 0; i < weights.rows(); i++)
		for (int j = 0; j < weights.cols(); j++)
			weights(i, j) = dist(gen);
}

//Definition of activation functions
// Activation Functions diagonal Jacobian
void sigmoid(Eigen::VectorXd& vec) {
	vec=vec.unaryExpr([](double x) {return 1.0 / (1.0 + exp(-x)); });
}
double sigmoid_derivative(const double x) { // derivative of sigmoid function, whereby x denotes the sigmoid function
	return x * (1.0 - x);
}
void Gelu(Eigen::VectorXd& vec) { // Slightly faster than sigmoid, but not as fast as relu; For transformer learning
	vec = vec.unaryExpr([](double x) {return 0.5 * x * (1 + std::tanh(std::sqrt(2 / (std::numbers::pi)) * (x + 0.0447 * std::pow(x, 3.0)))); });
}
double Gelu_derivative(const double x) {
	return 0.5 * (1 + std::tanh(std::sqrt(2 / (std::numbers::pi)) * (x + 0.0447 * std::pow(x, 3.0)))) + 0.5 * x * (1 / (std::numbers::pi * std::sqrt(2))) * std::exp(-0.5 * x * x);
}
void relu(Eigen::VectorXd& vec) { // Fast, for real-time applications
	vec = vec.unaryExpr([](double x) {return std::max(0.0, x); });
}
double relu_derivative(const double x) {
	return (x > 0) ? 1.0 : 0.0;
}
void leaky_relu(Eigen::VectorXd& vec) { // Fast, for real-time applications
	vec = vec.unaryExpr([](double x) {return (x > 0) ? x : 0.01 * x; });
}
double leaky_relu_derivative(const double x) {
	return (x > 0) ? 1.0 : 0.01;
}
void tanh_act(Eigen::VectorXd& vec) {
	vec = vec.unaryExpr([](double x) {return std::tanh(x); });
}
double tanh_act_derivative(const double x) {
	return 1.0 - (x * x);
}
void identity(Eigen::VectorXd& vec) {
	vec = vec.unaryExpr([](double x) {return x; });
}	
double identity_derivative(const double x) {
	return 1.0;
}
// Activation Functions non-diagonal Jacobian
void softmax(Eigen::VectorXd& vec) { // Softmax function
	double max_val = vec.maxCoeff(); // numerische Stabilität
	vec = (vec.array() - max_val).exp();
	double sum = vec.array().sum();
	vec = vec.unaryExpr([sum](double x) {return x / sum; });
}
Eigen::MatrixXd softmax_derivative(const Eigen::VectorXd& vec) { // derivative of softmax function
	Eigen::MatrixXd result(vec.size(), vec.size());
	for (int i = 0; i < vec.size(); i++) {
		for (int j = 0; j < vec.size(); j++) {
			if (i == j) {
				result(i, j) = vec(i) * (1 - vec(i));
			}
			else {
				result(i, j) = -vec(i) * vec(j);
			}
		}
	}
	return result;
}

//Function pointers for activation functions
void (* const sigmoid_ptr)(Eigen::VectorXd& vec) = &sigmoid;
double (*sigmoid_derivative_ptr)(const double) = &sigmoid_derivative;
void (*tanh_act_ptr)(Eigen::VectorXd& vec) = &tanh_act;
double (*tanh_act_derivative_ptr)(const double) = &tanh_act_derivative;
void (*identity_ptr)(Eigen::VectorXd& vec) = &identity;
double (*identity_derivative_ptr)(const double) = &identity_derivative;
void (*relu_ptr)(Eigen::VectorXd& vec) = &relu;
double (*relu_derivative_ptr)(const double) = &relu_derivative;
void (*leaky_relu_ptr)(Eigen::VectorXd& vec) = &leaky_relu;
double (*leaky_relu_derivative_ptr)(const double) = &leaky_relu_derivative;
void (*softmax_ptr)(Eigen::VectorXd& vec) = &softmax;
Eigen::MatrixXd(*softmax_derivative_ptr)(const Eigen::VectorXd&) = &softmax_derivative;

// String to enumerator registry activation functions
std::unordered_map<std::string, ActivationType> activation_function_to_enum_reg = {
	{"sigmoid", ActivationType::sigmoid},
	{"tanh_act", ActivationType::tanh_act},
	{"identity", ActivationType::identity},
	{"relu", ActivationType::relu},
	{"leaky_relu", ActivationType::leaky_relu}
};
std::unordered_map<ActivationType, std::string> activation_function_to_enum_reg_inverse = {
	{ActivationType::sigmoid, "sigmoid"},
	{ActivationType::tanh_act, "tanh_act"},
	{ActivationType::identity, "identity"},
	{ActivationType::relu, "relu"},
	{ActivationType::leaky_relu, "leaky_relu"}
};
std::unordered_map<std::string, ActivationType> activation_function_output_to_enum_reg = {
	{"sigmoid", ActivationType::sigmoid},
	{"tanh_act", ActivationType::tanh_act},
	{"identity", ActivationType::identity},
	{"relu", ActivationType::relu},
	{"leaky_relu", ActivationType::leaky_relu},
	{"softmax", ActivationType::softmax},
};
std::unordered_map<ActivationType, std::string> activation_function_output_to_enum_reg_inverse = {
	{ActivationType::sigmoid, "sigmoid"},
	{ActivationType::tanh_act, "tanh_act"},
	{ActivationType::identity, "identity"},
	{ActivationType::relu, "relu"},
	{ActivationType::leaky_relu, "leaky_relu"},
	{ActivationType::softmax,  "softmax"},
};

// Activation JacobianType registry
std::vector<DerivativeType> activation_derivative_type_reg = {
	DerivativeType::Diagonal_Jacobian,
	DerivativeType::Diagonal_Jacobian,
	DerivativeType::Diagonal_Jacobian,
	DerivativeType::Diagonal_Jacobian,
	DerivativeType::Diagonal_Jacobian,
	DerivativeType::NonDiagonal_Jacobian
};

//Pointer dictionary for activation functions of hidden Layers annd Input Layer
constexpr size_t ActivationTypeCountDJ = static_cast<size_t>(ActivationType::softmax);
std::array<AF_lib_hidden_layer, ActivationTypeCountDJ> activation_function_diag_ptr_reg = {
	AF_lib_hidden_layer{sigmoid_ptr, sigmoid_derivative_ptr},
	AF_lib_hidden_layer{tanh_act_ptr, tanh_act_derivative_ptr},
	AF_lib_hidden_layer{identity_ptr, identity_derivative_ptr},
	AF_lib_hidden_layer{relu_ptr, relu_derivative_ptr},
	AF_lib_hidden_layer{leaky_relu_ptr, leaky_relu_derivative_ptr},
};
// Pointer dictionary for activation functions with Jacobian as derivative for the Output Layer
constexpr size_t ActivationTypeCountNDJ = static_cast<size_t>(ActivationType::COUNT) - ActivationTypeCountDJ;
std::array<AF_lib_output_layer, ActivationTypeCountNDJ> activation_function_nondiag_ptr_reg = {
	AF_lib_output_layer{softmax_ptr, softmax_derivative_ptr},
};

int ActivationType_DJ_to_index(ActivationType activation) {
	return static_cast<size_t>(activation);
}
int ActivationType_NDJ_to_index(ActivationType activation) {
	return static_cast<size_t>(activation) - ActivationTypeCountDJ;
}

// Definitions of the loss functions
double mean_squared_error(const Eigen::VectorXd& y_true, const Eigen::VectorXd& y_pred) {
	return (y_true - y_pred).squaredNorm() / y_true.size();
}
double mean_squared_error_derivative(const Eigen::VectorXd& y_true, const Eigen::VectorXd& y_pred) {
	return 2*(y_pred - y_true).sum() / y_true.size();
}
Eigen::VectorXd mean_squared_error_derivative_vector(const Eigen::VectorXd& y_true, const Eigen::VectorXd& y_pred) {
	return 2 * (y_pred - y_true) / y_true.size();
}
double binary_cross_entropy(const Eigen::VectorXd& y_true, const Eigen::VectorXd& y_pred) {
	return -((y_true.array() * y_pred.array().max(epsilon).log() + (Eigen::VectorXd::Ones(y_true.size()) - y_true).array() * (Eigen::VectorXd::Ones(y_true.size()) - y_pred).array().max(epsilon).log()).sum()) / y_true.size();
}
double binary_cross_entropy_derivative(const Eigen::VectorXd& y_true, const Eigen::VectorXd& y_pred) {
	return -((y_true.array() / y_pred.array() - (Eigen::VectorXd::Ones(y_true.size()) - y_true).array() / (Eigen::VectorXd::Ones(y_true.size()) - y_pred).array()).sum()) / y_true.size();
}
Eigen::VectorXd binary_cross_entropy_derivative_vector(const Eigen::VectorXd& y_true, const Eigen::VectorXd& y_pred) {
	return - (y_true.array() / y_pred.array() - (Eigen::VectorXd::Ones(y_true.size()) - y_true).array() / (Eigen::VectorXd::Ones(y_true.size()) - y_pred).array()) / y_true.size();
}
double categorical_cross_entropy(const Eigen::VectorXd& y_true, const Eigen::VectorXd& y_pred) {
	return -((y_true.array() * y_pred.array().log()).sum()) / y_true.size();
}
Eigen::VectorXd categorical_cross_entropy_derivative_vector(const Eigen::VectorXd& y_true, const Eigen::VectorXd& y_pred) {
	return -((y_true.array() / y_pred.array())) / y_true.size();
}

//Function pointers for loss functions:
double (*mean_squared_error_ptr)(const Eigen::VectorXd&, const Eigen::VectorXd&) = &mean_squared_error;
double (*mean_squared_error_derivative_ptr)(const Eigen::VectorXd&, const Eigen::VectorXd&) = &mean_squared_error_derivative;
Eigen::VectorXd(*mean_squared_error_derivative_vector_ptr)(const Eigen::VectorXd&, const Eigen::VectorXd&) = &mean_squared_error_derivative_vector;
double (*binary_cross_entropy_ptr)(const Eigen::VectorXd&, const Eigen::VectorXd&) = &binary_cross_entropy;
double (*binary_cross_entropy_derivative_ptr)(const Eigen::VectorXd&, const Eigen::VectorXd&) = &binary_cross_entropy_derivative;
Eigen::VectorXd (*binary_cross_entropy_derivative_vector_ptr)(const Eigen::VectorXd&, const Eigen::VectorXd&) = &binary_cross_entropy_derivative_vector;
double (*categorical_cross_entropy_ptr)(const Eigen::VectorXd&, const Eigen::VectorXd&) = &categorical_cross_entropy;
Eigen::VectorXd(*categorical_cross_entropy_derivative_vector_ptr)(const Eigen::VectorXd&, const Eigen::VectorXd&) = &categorical_cross_entropy_derivative_vector;

// String to enumerator registry loss functions
std::map<std::string, LossType> loss_function_to_enum_reg = {
	{"mean_squared_error", LossType::Mean_Squared_Error},
	{"binary_cross_entropy", LossType::Binary_Cross_Entropy},
	{"categorical_cross_entropy", LossType::Categorical_Cross_Entropy}
};


// Pointer dictionary for loss functions:
constexpr size_t LossTypeCount = static_cast<size_t>(LossType::COUNT);
std::array<LossFunction, LossTypeCount> loss_function_ptr_reg = {
	LossFunction{mean_squared_error_ptr, mean_squared_error_derivative_vector_ptr},
	LossFunction{binary_cross_entropy_ptr, binary_cross_entropy_derivative_vector_ptr},
	LossFunction{categorical_cross_entropy_ptr, categorical_cross_entropy_derivative_vector_ptr}
};


// Template specialization for the delta layer of the output layer with non-diagonal Jacobian.
template<LossType L, ActivationType A>
struct Calculations_Output_Layer<DerivativeType::NonDiagonal_Jacobian, L, A> {
	Eigen::VectorXd calculation_forward_propagation_output_layer(const Eigen::VectorXd& input_vector, const Eigen::MatrixXd& output_matrix) {
		Eigen::VectorXd result = output_matrix * input_vector;
		activation_function_nondiag_ptr_reg[static_cast<size_t>(A) - ActivationTypeCountDJ].activation_ptr(result);
		return result;
	};
	Delta_Layer calculation_backward_propagation_output_layer(const Eigen::VectorXd& input_output_layer, const Eigen::VectorXd& result_output_layer, const Eigen::VectorXd& target) {
		Eigen::VectorXd delta_layer_i = activation_function_nondiag_ptr_reg[static_cast<size_t>(A) - ActivationTypeCountDJ].activation_derivative_ptr(result_output_layer).transpose() * loss_function_ptr_reg[static_cast<size_t>(L)].loss_function_derivative_vector_ptr(target, result_output_layer);
		Eigen::MatrixXd delta_layer_i_matrix = delta_layer_i * input_output_layer.transpose();
		Delta_Layer delta_layer_i_result;
		delta_layer_i_result.matrix = delta_layer_i_matrix;
		delta_layer_i_result.vector = delta_layer_i;
		return delta_layer_i_result;
	}
};
// Template specialization for the delta layer of the output layer with diagonal Jacobian.
template<LossType L, ActivationType A>
struct Calculations_Output_Layer<DerivativeType::Diagonal_Jacobian, L, A> {
	Eigen::VectorXd calculation_forward_propagation_output_layer(const Eigen::VectorXd& input_vector, const Eigen::MatrixXd& output_matrix) {
		Eigen::VectorXd result = output_matrix * input_vector;
		activation_function_diag_ptr_reg[static_cast<size_t>(A)].activation_ptr(result);
		return result;
	};
	Delta_Layer calculation_backward_propagation_output_layer(const Eigen::VectorXd& input_output_layer, const Eigen::VectorXd& result_output_layer, const Eigen::VectorXd& target) {
		Eigen::VectorXd delta_layer_i = loss_function_ptr_reg[static_cast<size_t>(L)].loss_function_derivative_vector_ptr(target, result_output_layer).array() * result_output_layer.unaryExpr(activation_function_diag_ptr_reg[static_cast<size_t>(A)].activation_derivative_ptr).array();
		Eigen::MatrixXd delta_layer_i_matrix = delta_layer_i * input_output_layer.transpose();
		Delta_Layer delta_layer_i_result;
		delta_layer_i_result.matrix = delta_layer_i_matrix;
		delta_layer_i_result.vector = delta_layer_i;
		return delta_layer_i_result;
	}

};
// Special Output Layer Delta Templates
template<>
struct Calculations_Output_Layer<DerivativeType::Diagonal_Jacobian ,LossType::Binary_Cross_Entropy, ActivationType::sigmoid> {
	Eigen::VectorXd calculation_forward_propagation_output_layer(const Eigen::VectorXd& input_vector, const Eigen::MatrixXd& output_matrix) {
		Eigen::VectorXd result = output_matrix * input_vector;
		activation_function_diag_ptr_reg[static_cast<size_t>(ActivationType::sigmoid)].activation_ptr(result);
		return result;
	};
	Delta_Layer calculation_backward_propagation_output_layer(const Eigen::VectorXd& input_output_layer, const Eigen::VectorXd& result_output_layer, const Eigen::VectorXd& y_true) {
		Eigen::VectorXd delta_layer_i = (result_output_layer - y_true);
		Eigen::MatrixXd delta_layer_i_matrix = delta_layer_i * input_output_layer.transpose();
		Delta_Layer delta_layer_i_result;
		delta_layer_i_result.matrix = delta_layer_i_matrix;
		delta_layer_i_result.vector = delta_layer_i;
		return delta_layer_i_result;
	}
};
template<>
struct Calculations_Output_Layer<DerivativeType::NonDiagonal_Jacobian, LossType::Categorical_Cross_Entropy, ActivationType::softmax> {
	Eigen::VectorXd calculation_forward_propagation_output_layer(const Eigen::VectorXd& input_vector, const Eigen::MatrixXd& output_matrix) {
		Eigen::VectorXd result = output_matrix * input_vector;
		activation_function_nondiag_ptr_reg[static_cast<size_t>(ActivationType::softmax) - ActivationTypeCountDJ].activation_ptr(result);
		return result;
	};
	Delta_Layer calculation_backward_propagation_output_layer(const Eigen::VectorXd& input_output_layer, const Eigen::VectorXd& result_output_layer, const Eigen::VectorXd& y_true) {
		Eigen::VectorXd delta_layer_i = (result_output_layer - y_true);
		Eigen::MatrixXd delta_layer_i_matrix = delta_layer_i * input_output_layer.transpose();
		Delta_Layer delta_layer_i_result;
		delta_layer_i_result.matrix = delta_layer_i_matrix;
		delta_layer_i_result.vector = delta_layer_i;
		return delta_layer_i_result;
	}
};

template<DerivativeType D, LossType L, ActivationType A>
Calc_Output_Layer make_an_output_layer() {
	Calc_Output_Layer calc;
	calc.Calc_Forward_Pointer = [](const Eigen::VectorXd& input_vector, const Eigen::MatrixXd& output_matrix) {
		return Calculations_Output_Layer<D, L, A>().calculation_forward_propagation_output_layer(input_vector, output_matrix);
		};
	calc.Calc_Backward_Pointer = [](const Eigen::VectorXd& input_output_layer, const Eigen::VectorXd& result_output_layer, const Eigen::VectorXd& target) {
		return Calculations_Output_Layer<D, L, A>().calculation_backward_propagation_output_layer(input_output_layer, result_output_layer, target);
		};
	return calc;
}

// Calculation Function dispatcher
Calc_Output_Layer calculations_output_layer(LossType L, ActivationType A) {
	switch (L)
	{
	case LossType::Mean_Squared_Error:
		switch (A)
		{
		case ActivationType::sigmoid:
			return make_an_output_layer<DerivativeType::Diagonal_Jacobian, LossType::Mean_Squared_Error, ActivationType::sigmoid>();
		case ActivationType::tanh_act:
			return make_an_output_layer<DerivativeType::Diagonal_Jacobian, LossType::Mean_Squared_Error, ActivationType::tanh_act>();
		case ActivationType::identity:
			return make_an_output_layer<DerivativeType::Diagonal_Jacobian, LossType::Mean_Squared_Error, ActivationType::identity>();
		case ActivationType::relu:
			return make_an_output_layer<DerivativeType::Diagonal_Jacobian, LossType::Mean_Squared_Error, ActivationType::relu>();
		case ActivationType::leaky_relu:
			return make_an_output_layer<DerivativeType::Diagonal_Jacobian, LossType::Mean_Squared_Error, ActivationType::leaky_relu>();
		case ActivationType::softmax:
			return make_an_output_layer<DerivativeType::NonDiagonal_Jacobian, LossType::Mean_Squared_Error, ActivationType::softmax>();
		default:
			throw std::invalid_argument("Invalid activation function for Mean Squared Error loss.");
		}
	case LossType::Binary_Cross_Entropy:
		switch (A)
		{
		case ActivationType::sigmoid:
			return make_an_output_layer<DerivativeType::Diagonal_Jacobian, LossType::Binary_Cross_Entropy, ActivationType::sigmoid>();
		case ActivationType::tanh_act:
			return make_an_output_layer<DerivativeType::Diagonal_Jacobian, LossType::Binary_Cross_Entropy, ActivationType::tanh_act>();
		case ActivationType::identity:
			return make_an_output_layer<DerivativeType::Diagonal_Jacobian, LossType::Binary_Cross_Entropy, ActivationType::identity>();
		case ActivationType::relu:
			return make_an_output_layer<DerivativeType::Diagonal_Jacobian, LossType::Binary_Cross_Entropy, ActivationType::relu>();
		case ActivationType::leaky_relu:
			return make_an_output_layer<DerivativeType::Diagonal_Jacobian, LossType::Binary_Cross_Entropy, ActivationType::leaky_relu>();
		case ActivationType::softmax:
			return make_an_output_layer<DerivativeType::NonDiagonal_Jacobian, LossType::Binary_Cross_Entropy, ActivationType::softmax>();
		default:
			throw std::invalid_argument("Invalid activation function for Binary Cross Entropy loss.");
		}
	case LossType::Categorical_Cross_Entropy:
		switch (A)
		{
		case ActivationType::sigmoid:
			return make_an_output_layer<DerivativeType::Diagonal_Jacobian, LossType::Categorical_Cross_Entropy, ActivationType::sigmoid>();
		case ActivationType::tanh_act:
			return make_an_output_layer<DerivativeType::Diagonal_Jacobian, LossType::Categorical_Cross_Entropy, ActivationType::tanh_act>();
		case ActivationType::identity:
			return make_an_output_layer<DerivativeType::Diagonal_Jacobian, LossType::Categorical_Cross_Entropy, ActivationType::identity>();
		case ActivationType::relu:
			return make_an_output_layer<DerivativeType::Diagonal_Jacobian, LossType::Categorical_Cross_Entropy, ActivationType::relu>();
		case ActivationType::leaky_relu:
			return make_an_output_layer<DerivativeType::Diagonal_Jacobian, LossType::Categorical_Cross_Entropy, ActivationType::leaky_relu>();
		case ActivationType::softmax:
			return make_an_output_layer<DerivativeType::NonDiagonal_Jacobian, LossType::Categorical_Cross_Entropy, ActivationType::softmax>();
		default:
			throw std::invalid_argument("Invalid activation function for Categorical Cross Entropy loss.");
		}
	}
	
}

void initialization(Eigen::MatrixXd& weights, ActivationType A) {
	switch (A) {
	case ActivationType::relu:
	case ActivationType::leaky_relu:
		init_he_normal(weights);
		break;

	case ActivationType::sigmoid:
	case ActivationType::tanh_act:
	case ActivationType::identity:
		init_glorot_normal(weights);
		break;

	case ActivationType::softmax:
		init_glorot_uniform(weights);
		break;

	default:
		throw std::runtime_error("Unsupported activation for initialization.");
	}
}


// Check for special loss function-activation function combinations
bool IsValidActivationForLoss(LossType loss, ActivationType activation) {
	switch (loss) {
	case LossType::Categorical_Cross_Entropy:
		return activation == ActivationType::softmax;
	case LossType::Binary_Cross_Entropy:
		return activation == ActivationType::sigmoid;
	default:
		return true;  // Toleranter Fallback für unbekannte Kombinationen
	}
}

// Template definition for the neural network configuration class.
template<bias B>
class nn_configuration;

// This class is used to configure a neural network entirely without bias.
template<>
class nn_configuration<bias::none> {
public:
	struct Layer { // This struct represents a layer in the neural network.
		Eigen::MatrixXd matrix;
		ActivationType activation_function;
	};
	struct Output_Layer { // This struct represents the output layer of the neural network.
		Eigen::MatrixXd matrix;
		ActivationType activation_function;
		Calc_Output_Layer calculations;
	};
	//Konstruktoren
	nn_configuration(int data_size, int init_num_neurons, int num_features, std::string loss_function, std::string input_af, std::string output_af, double learning_rate_update);
	//Ausgabe der privaten Variablen
	std::vector<Layer>& get_m_config() { return m_config;};
	Eigen::MatrixXd& get_m_config_matrix(int i) { return m_config[i].matrix; };
	int& get_num_hidden_layers() { return num_layers;};
	double& get_learning_rate() { return learning_rate; };
	//Funktionsdefinitionen
	void cout_config();
	void add(int num_neurons, std::string activation_function);
	nlohmann::json convert_to_json();
	Eigen::VectorXd calculation_forward_propagation_single_layer(const Eigen::VectorXd& input_vector, int layer_number);
	void learning_epoch(const Eigen::VectorXd& input_data, const Eigen::VectorXd& target_data);
	Delta_Layer calculation_backward_propagation_single_layer(const Eigen::MatrixXd& matrix_layer_ip1, const Eigen::VectorXd& delta_layer_ip1, const Eigen::VectorXd& input_layer_i, const Eigen::VectorXd& result_layer_i, int layer_number);
	Eigen::VectorXd prediction(Eigen::VectorXd& input_vector);
private:
	LossType Loss_Function;
	int num_layers = 0;
	std::vector<Layer> m_config;
	double learning_rate = 0.01;
	Output_Layer output_config;
};

nn_configuration<bias::none>::nn_configuration(int data_size, int init_num_neurons, int num_features, std::string loss_function,std::string input_af, std::string output_af, double learning_rate_update) {
	try {
		LossType init_lf_ptr_vec = loss_function_to_enum_reg.at(loss_function);
	}
	catch (const std::out_of_range& e) {
		std::cerr << "Activation function not found: " << loss_function << std::endl;
		std::cerr << "Error: " << e.what() << std::endl;
		std::cerr << "Default value \"mean_squared_error\" assigned" << std::endl;
		loss_function = "mean_squared_error";
	}
	Loss_Function = loss_function_to_enum_reg.at(loss_function);
	learning_rate = learning_rate_update;
	// Input Layer
	Eigen::MatrixXd input_mat_init(init_num_neurons, data_size);
	try {
		 ActivationType init_af_ptr_vec = activation_function_to_enum_reg.at(input_af);
	}
	catch (const std::out_of_range& e) {
		std::cerr << "Input_Layer Activation function not found: " << input_af << std::endl;
		std::cerr << "Error: " << e.what() << std::endl;
		std::cerr << "Default value \"identity\" assigned" << std::endl;
		input_af = "identity";
	}
	initialization(input_mat_init, activation_function_to_enum_reg.at(input_af));
	m_config.push_back({input_mat_init, activation_function_to_enum_reg.at(input_af)});
	// Output Layer
	Eigen::MatrixXd output_mat_init(num_features, init_num_neurons);
	Calc_Output_Layer calc;
	try {
		calc = calculations_output_layer(Loss_Function, activation_function_output_to_enum_reg.at(output_af));
	}
	catch (const std::out_of_range& e) {
		std::cerr << "Output-Layer Activation function not found: " << output_af << std::endl;
		std::cerr << "Error: " << e.what() << std::endl;
		std::cerr << "Default value \"identity\" assigned" << std::endl;
		output_af = "identity";
		calc = calculations_output_layer(Loss_Function, activation_function_output_to_enum_reg.at(output_af));
	}
	initialization(output_mat_init, activation_function_output_to_enum_reg.at(output_af));
	output_config = {output_mat_init, activation_function_output_to_enum_reg.at(output_af), calc};

	num_layers = 2;
};

void nn_configuration<bias::none>::cout_config() {
	for (int i = 0; i < num_layers-1; i++) {
		std::cout << "Layer " << i << ": " << std::endl;
		std::cout << m_config[i].matrix << std::endl;
		std::cout << "Activation: " << activation_function_to_enum_reg_inverse.at(m_config[i].activation_function) << std::endl;
	}
	std::cout << "Output Layer: " << std::endl;
	std::cout << output_config.matrix << std::endl;
	std::cout << "Activation: " << activation_function_output_to_enum_reg_inverse.at(output_config.activation_function) << std::endl;
}
 void nn_configuration<bias::none>::add(int num_neurons, std::string activation_function) {
	Eigen::MatrixXd mat = m_config[num_layers - 2].matrix;
	auto num_row_prev_layer = mat.rows();
	auto num_col_prev_layer = mat.cols();
	Eigen::MatrixXd hidden_layer(num_row_prev_layer, num_neurons);
	try {
		ActivationType activation_function_ptr_vec = activation_function_to_enum_reg.at(activation_function);
	}
	catch (const std::out_of_range& e) {
		std::cerr << "Activation function not found: " << activation_function << std::endl;
		std::cerr << "Error: " << e.what() << std::endl;
		std::cerr << "Default value \"identity\" assigned" << std::endl;
		activation_function = "identity";
	}
	initialization(hidden_layer, activation_function_to_enum_reg.at(activation_function));
	if (num_row_prev_layer != num_neurons)
	{
		Eigen::MatrixXd mat_new(num_neurons, num_col_prev_layer);
		initialization(mat_new, m_config[num_layers - 2].activation_function);
		m_config[num_layers - 2].matrix = mat_new;
	}
	m_config.push_back({ hidden_layer, activation_function_to_enum_reg.at(activation_function)}); // Example activation function
	num_layers++;
};
 nlohmann::json nn_configuration<bias::none>::convert_to_json() {
	 nlohmann::json m_config_json;
	 for (int i = 0; i < num_layers-1; i++) {
		 Eigen::MatrixXd mat = m_config[i].matrix;
		 std::string af = activation_function_to_enum_reg_inverse.at(m_config[i].activation_function);
		 m_config_json["Layer "+std::to_string(i)][0]=mat;
		 m_config_json["Layer " + std::to_string(i)][1] = af;
	 }
	 return m_config_json;
 };
 Eigen::VectorXd nn_configuration<bias::none>::calculation_forward_propagation_single_layer(const Eigen::VectorXd& input_vector, int layer_number) {
	 Eigen::VectorXd result = m_config[layer_number].matrix * input_vector ;
	 activation_function_diag_ptr_reg[static_cast<size_t>(m_config[layer_number].activation_function)].activation_ptr(result);
	 return result;
 };
 Delta_Layer nn_configuration<bias::none>::calculation_backward_propagation_single_layer(const Eigen::MatrixXd& matrix_layer_ip1, const Eigen::VectorXd& delta_layer_ip1, const Eigen::VectorXd& input_layer_i, const Eigen::VectorXd& result_layer_i, int layer_number) {
	 Eigen::VectorXd delta_layer_i = (matrix_layer_ip1.transpose() * delta_layer_ip1).array() * result_layer_i.unaryExpr(activation_function_diag_ptr_reg[static_cast<size_t>(m_config[layer_number].activation_function)].activation_derivative_ptr).array();
	 Eigen::MatrixXd delta_layer_i_matrix = delta_layer_i * input_layer_i.transpose();
	 Delta_Layer delta_layer_i_result;
	 delta_layer_i_result.matrix = delta_layer_i_matrix; 
	 delta_layer_i_result.vector = delta_layer_i;
	 return delta_layer_i_result;
 };
 void nn_configuration<bias::none>::learning_epoch(const Eigen::VectorXd & input_data, const Eigen::VectorXd & target_data) {
	 // Forward Propagation
	 std::vector<Eigen::VectorXd> result;
	 result.push_back(input_data);
	 for (int i = 0; i < num_layers - 1; i++) {
		 result.push_back(calculation_forward_propagation_single_layer(result[i], i));
	 }
	 result.push_back(output_config.calculations.Calc_Forward_Pointer(result[num_layers - 1], output_config.matrix));

	 // Backward Propagation
	 Delta_Layer delta_layer = output_config.calculations.Calc_Backward_Pointer(result[num_layers - 1], result[num_layers], target_data);
	 Eigen::MatrixXd cache_current_layer_matrix = output_config.matrix;
	 output_config.matrix = output_config.matrix - (learning_rate * delta_layer.matrix);
	 for (int i = num_layers - 2; i >= 0; i--) {
		 delta_layer = calculation_backward_propagation_single_layer(cache_current_layer_matrix, delta_layer.vector, result[i], result[i + 1], i);
		 cache_current_layer_matrix = m_config[i].matrix;
		 m_config[i].matrix = m_config[i].matrix - (learning_rate * delta_layer.matrix);
	 }
 };
 Eigen::VectorXd nn_configuration<bias::none>::prediction(Eigen::VectorXd & input_vector) {
	 for (int i = 0; i < num_layers - 1; i++) {
		 input_vector = calculation_forward_propagation_single_layer(input_vector, i);
	 }
	 input_vector = output_config.calculations.Calc_Forward_Pointer(input_vector, output_config.matrix);

	 return input_vector;
 };

 // This class is used to configure a neural network with bias allowed.
 template<>
 class nn_configuration<bias::bias_allowed>:nn_configuration<bias::none> {
 public:
	 nlohmann::json m_config;
	 int num_hidden_layers = 0;
	 nn_configuration(int data_size, int init_num_neurons, int num_features, std::string loss_function,std::string init_af, std::string output_af, bool bias, double learning_rate_update);
	 void add(int num_neurons);
 };

 nn_configuration<bias::bias_allowed>::nn_configuration(int data_size, int init_num_neurons, int num_features, std::string loss_function,std::string init_af, std::string output_af, bool bias, double learning_rate_update) :nn_configuration<bias::none>::nn_configuration(data_size, init_num_neurons, num_features, loss_function, init_af, output_af, learning_rate_update) {
	 if (bias) {
		 Eigen::VectorXd bias_init = Eigen::VectorXd::Random(num_features);
	 }
 };
 void nn_configuration<bias::bias_allowed>::add(int num_neurons) {
	 Eigen::MatrixXd mat = m_config["layer " + std::to_string(num_hidden_layers - 1)];
	 int num_row_prev_layer = mat.rows();
	 int num_col_prev_layer = mat.cols();
	 Eigen::MatrixXd hidden_layer = Eigen::MatrixXd::Random(num_row_prev_layer, num_neurons);
	 Eigen::MatrixXd mat_new = Eigen::MatrixXd::Random(num_neurons, num_col_prev_layer);
	 m_config["layer " + std::to_string(num_hidden_layers - 1)] = mat_new;
	 m_config["layer " + std::to_string(num_hidden_layers)] = hidden_layer;
	 num_hidden_layers++;
 };

 // This class is used to configure a neural network with exclusively bias.
 template<>
 class nn_configuration<bias::exclusively_with_bias>:nn_configuration<bias::none> {
 public:
	 nlohmann::json m_config;
	 int num_hidden_layers = 0;
	 nn_configuration(int data_size, int init_num_neurons, int num_features, std::string loss_function, std::string init_af, std::string output_af, double learning_rate_update);
	 void add(int num_neurons);
 };

 nn_configuration<bias::exclusively_with_bias>::nn_configuration(int data_size, int init_num_neurons, int num_features, std::string loss_function, std::string init_af, std::string output_af, double learning_rate_update) :nn_configuration<bias::none>::nn_configuration(data_size, init_num_neurons, num_features, loss_function, init_af, output_af, learning_rate_update) {
	Eigen::VectorXd bias_init = Eigen::VectorXd::Random(num_features);
 };
 void nn_configuration<bias::exclusively_with_bias>::add(int num_neurons) {
	 Eigen::MatrixXd mat = m_config["layer " + std::to_string(num_hidden_layers - 1)];
	 int num_row_prev_layer = mat.rows();
	 int num_col_prev_layer = mat.cols();
	 Eigen::MatrixXd hidden_layer = Eigen::MatrixXd::Random(num_row_prev_layer, num_neurons);
	 Eigen::MatrixXd mat_new = Eigen::MatrixXd::Random(num_neurons, num_col_prev_layer);
	 m_config["layer " + std::to_string(num_hidden_layers - 1)] = mat_new;
	 m_config["layer " + std::to_string(num_hidden_layers)] = hidden_layer;
	 num_hidden_layers++;
 };


 // Functions to read image and label data from files.
 image_data input_image_data(std::string file_path) {
	 std::ifstream file(file_path, std::ios::binary);

	 image_data data;
	 uint32_t header_len;

	 file.read(reinterpret_cast<char*>(&header_len), sizeof(uint32_t));
	 std::string dictionary(header_len, '\0');
	 file.read(dictionary.data(), header_len);

	 nlohmann::json header_dict = nlohmann::json::parse(dictionary);
	 std::vector<int> shape = header_dict["shape"];

	 std::cout << "Header gelesen: " << shape[0] << " Bilder, " << shape[1] << "x" << shape[2] << std::endl;

	 std::vector<Eigen::VectorXd> images(shape[0]);

	 for (int i = 0; i < shape[0]; ++i) {
		 int pixel_count = shape[1] * shape[2];

		 // 1. Temporärer float-Puffer
		 std::vector<float> temp(pixel_count);
		 file.read(reinterpret_cast<char*>(temp.data()), pixel_count * sizeof(float));

		 // 2. Kopiere mit Konvertierung nach double
		 images[i] = Eigen::VectorXd(pixel_count);
		 for (int j = 0; j < pixel_count; ++j) {
			 images[i][j] = static_cast<double>(temp[j]);
		 }
	 }
	 file.close();
	 data = { shape[0], shape[1], shape[2], images };
	 return data;
 }

 label_data input_label_data(std::string file_path) {
	 std::ifstream file(file_path, std::ios::binary);

	 label_data data;
	 uint32_t header_len;

	 file.read(reinterpret_cast<char*>(&header_len), sizeof(uint32_t));
	 std::string dictionary(header_len, '\0');
	 file.read(dictionary.data(), header_len);

	 nlohmann::json header_dict = nlohmann::json::parse(dictionary);
	 std::string label_type = header_dict["type"];
	 std::vector<std::string> label_classes = header_dict["classes"];
	 std::vector<int> shape = header_dict["shape"];

	 std::cout << "Header gelesen: " << shape[0] << " Bilder, " << std::endl;

	 std::vector<int> labels(shape[0]);
	 file.read(reinterpret_cast<char*>(labels.data()), shape[0] * sizeof(int));

	 file.close();
	 data = { shape[0], label_type, label_classes, labels };
	 return data;
 }
 void display_image(const std::vector<float>& image, const int label, int height, int width) {
	 cv::Mat matrix(height, width, CV_32F);
	 for (int i = 0; i < height; i++) { // Resize the first image to 28x28 for display purposes
		 for (int j = 0; j < width; j++) {
			 matrix.at<float>(i, j) = image[j + i * width];
		 }
	 }
	 cv::namedWindow(std::to_string(label), cv::WINDOW_NORMAL);
	 cv::imshow(std::to_string(label), matrix);
	 cv::waitKey(0); // Wait for a key press to close the window
 }

 std::unordered_map<std::string, Eigen::VectorXd> onehot_label_mapping(std::vector<std::string>& labels) {
	 std::set<std::string> unique_labels(labels.begin(), labels.end()); // Get unique labels
	 std::unordered_map<std::string, Eigen::VectorXd> label_map;
	 int class_index = 0;
	 for (const std::string& label : unique_labels) {
		 Eigen::VectorXd onehot_vector = Eigen::VectorXd::Zero(unique_labels.size());
		 onehot_vector(class_index++) = 1.0; // Set the current class index to 1
		 label_map[label] = onehot_vector; // Map the label to its one-hot vector
	 }
	 return label_map;
 };

int main() {
	// Daten
	image_data x_train_image_data = input_image_data(R"(C:\Users\Thilo\Desktop\C++\first project\datasets\x_train.bin)");
	label_data y_train_label_data = input_label_data(R"(C:\Users\Thilo\Desktop\C++\first project\datasets\y_train.bin)");
	image_data x_val_image_data = input_image_data(R"(C:\Users\Thilo\Desktop\C++\first project\datasets\x_val.bin)");
	label_data y_val_label_data = input_label_data(R"(C:\Users\Thilo\Desktop\C++\first project\datasets\y_val.bin)");

	std::unordered_map<std::string, Eigen::VectorXd> onehot_map = onehot_label_mapping(y_train_label_data.label_classes);
	std::vector<Eigen::VectorXd> y_train_label_data_classification;
	for (int i = 0; i < y_train_label_data.num_labels; i++) {
		y_train_label_data_classification.push_back(onehot_map[y_train_label_data.label_classes[y_train_label_data.labels[i]]]);
	}
	std::vector<Eigen::VectorXd> y_val_label_data_classification;
	for (int i = 0; i < y_val_label_data.num_labels; i++) {
		y_val_label_data_classification.push_back(onehot_map[y_val_label_data.label_classes[y_val_label_data.labels[i]]]);
	}

	//Definition des neuronalen Netzwerks
	nn_configuration<bias::none> nn(x_train_image_data.height* x_train_image_data.width, 350, y_train_label_data.label_classes.size(), "categorical_cross_entropy", "leaky_relu", "softmax", 0.001);
	nn.add(200, "leaky_relu");
	nn.add(100, "leaky_relu");

	// Erste Trainingsepoche
	std::mt19937 rng(59); // Initialisiere den Zufallszahlengenerator mit einem festen Seed
	std::vector<size_t> indices(x_train_image_data.num_images);
	std::iota(indices.begin(), indices.end(), 0); // Fülle mit 0,1,2,...,N-1

	for (int i = 0; i < 2; i++)
	{
		for (int j=0;j<2;j++)
		{
			std::shuffle(std::begin(indices), std::end(indices), rng);
			nn.learning_epoch(x_train_image_data.images[indices[j]], y_train_label_data_classification[indices[j]]);
		}
	}
	std::cout << "Training abgeschlossen." << std::endl;
	int correct_prediction_count = 0;
	int validation_num = 2;
	for (int i=0;i<validation_num;i++)
	{
		Eigen::VectorXd prediction = nn.prediction(x_val_image_data.images[i]);
		int index_max;
		prediction.maxCoeff(&index_max); // Get the index of the maximum value
		Eigen::VectorXd prediction_onehot = Eigen::VectorXd::Zero(y_train_label_data.label_classes.size());
		prediction_onehot(index_max) = 1.0; // Set the predicted class to 1
		bool is_correct;
		is_correct = (y_val_label_data_classification[i] == prediction_onehot) ? true : false;
		if (is_correct) {
			correct_prediction_count++;
		}
	}
	std::cout << "Anzahl der korrekten Vorhersagen: " << correct_prediction_count << " von " << validation_num << std::endl;
	std::cout << "Genauigkeit: " << static_cast<double>(correct_prediction_count) / validation_num * 100.0 << "%" << std::endl;

	// Vorhersage Epoche
}