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