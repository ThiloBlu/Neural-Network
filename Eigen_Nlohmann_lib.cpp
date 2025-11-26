#include <iostream>
#include <Eigen/Dense>
#include <fstream>
#include <nlohmann/json.hpp>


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
			const int rows = j.size();

			V.resize(rows);
			for (int i = 0; i < rows; ++i) {
				V(i) = j.at(i).at(0).get<double>();
			}
		}// specifies how nlohmann::json is converted back into a Eigen::MatriXd
	};
}







int main() {
	std::ifstream datei("matrix.json");
	nlohmann::json j;
	datei >> j;
	Eigen::MatrixXd m_file = j["M1"];
	std::cout << "Matrix from file: " << m_file << std::endl;
	std::ifstream vectorin("vector.json");
	nlohmann::json in;
	vectorin >> in;
	Eigen::VectorXd v_file = in["V1"];
	std::cout << "Row size " << in["V1"].size() << std::endl;
	std::cout << "Vector from file: " << v_file << std::endl;
	Eigen::MatrixXd m{ {2,3,5},{7,11,13},{17,19,23} };
	std::cout << m << std::endl;
	Eigen::VectorXd vec{ {3, 5, 11} };
	Eigen::VectorXd result = m * vec;
	std::cout << "Result: " << result << std::endl;

	nlohmann::json datareg;
	datareg = nlohmann::json::object();
	nlohmann::json temp;
	temp["Matrix"] = m;
	temp["Vector"] = { true, vec };
	datareg["layer 1"] = temp;
	std::cout << std::setw(4) << datareg["layer 1"]["Vector"][0] << '\n';

	nlohmann::json mat;
	mat["M1"] = m;
	nlohmann::json vect;
	vect["V1"] = vec;
	std::cout << "Typ: " << mat.type_name() << std::endl;
	std::cout << "Typ: " << vect.type_name() << std::endl;
	std::ofstream fileout("vector.json");
	std::cout << std::setw(4) << vect << '\n';
	fileout << std::setw(4) << vect << std::endl;
	//std::ofstream datei("matrix.json");
	//std::cout << std::setw(4) << mat << '\n';
	//datei << std::setw(4) << mat << std::endl;
	/*nn_configuration<bias::none> first_nn(4, 4, "jurgen");
	Eigen::VectorXd input_vector{ {-100, 100, 100, 100} };
	Eigen::MatrixXd mat = Eigen::MatrixXd::Identity(4, 4);
	double (*func_ptr)(double) = &leaky_relu;
	std::vector<Eigen::VectorXd> result = first_nn.calculation_forward_propagation_per_layer(input_vector, mat, func_ptr);
	std::cout << "Result of layer 0: " << result[1] << std::endl;
	std::cout << "Result of layer 0 input: " << result[0] << std::endl;*/

	/*nn_configuration<bias::none> first_nn(4, 4, "identity", 0.01);
	first_nn.add(3, "leaky_relu");
	first_nn.add(5, "sigmoid");
	first_nn.cout_config();
	Eigen::VectorXd input_vector{ {1.0, 0, 0, 0} };
	Eigen::VectorXd vector{ {3.2, 5.7, 11.9, 17.3} };
	double sum = (vector - input_vector).sum();
	std::cout << "Sum: " << sum << std::endl;
	std::vector<std::vector<Eigen::VectorXd>> Result;
	for (int i = 0; i < first_nn.get_num_hidden_layers(); i++) {
		std::vector<Eigen::VectorXd> result = first_nn.calculation_forward_propagation_single_layer(input_vector, i);
		std::cout << "Result of layer " << i << ": " << result[1] << std::endl;
		input_vector = result[1];
		Result.push_back(result);
	}
	std::cout << "Final result: " << input_vector << std::endl;
	for (int i = 0; i < Result.size(); i++) {
		std::cout << "Result of layer " << i << " input: " << Result[i][0] << std::endl;
		std::cout << "Result of layer " << i << " output: " << Result[i][1] << std::endl;
	}
	Eigen::VectorXd test = vector.array() / input_vector.array();
	Eigen::VectorXd test2{ {1.0, 0, 0, 0} };
	Eigen::MatrixXd ab = test2 * vector.transpose();
	std::cout << std::endl << ab << std::endl;*/
}