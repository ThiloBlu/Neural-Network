#include <iostream>
#include <vector>
#include <memory>
#include <functional>
#include <string>
#include <thread>
#include <mutex>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <future>
#include <execution>

class Matrix
{
public:
	std::vector<std::vector<double>> matrix;
	Matrix(int column,int row) {
		this->matrix.resize(row);
		for (int i = 0; i < row; ++i) {
			this->matrix[i].resize(column);
		}
		for (int i = 0; i < row; ++i) {
			for (int j = 0; j < column; ++j) {
				if (i == j) {
					this->matrix[i][j] = 1;
				}
				else {
					this->matrix[i][j] = 0;
				}
			}
		}
	};

private:

};

class Vector
{
public:
	std::vector<double> vector;
	Vector() {
		vector.resize(4);
		for (int i = 0; i < vector.size(); ++i) {
			vector[i] = 0;
		}
	};
	Vector(std::initializer_list<double> list) {
		vector.resize(list.size());
		int i = 0;
		for (auto& item : list) {
			vector[i] = item;
			i++;
		}
	};
	void cout() {
		std::cout << "(";
		for (int i = 0; i < vector.size(); ++i) {
			if (i < vector.size() - 1) {
				std::cout << this->vector[i] << ",";
			}
			else {
				std::cout << this->vector[i] << ")"<< std::endl;
			}
		}
	};
	Vector operator+(Vector& b) {
		if (this->vector.size() == b.vector.size()) {
			Vector c;
			c.vector.resize(this->vector.size());
			for (int i = 0; i < this->vector.size(); ++i) {
				c.vector[i] = this->vector[i] + b.vector[i];
			}
			return c;
		}
		if (this->vector.size()>b.vector.size()){
			Vector d = b;
			d.vector.resize(this->vector.size());
			Vector c;
			c.vector.resize(this->vector.size());
			for (int i = 0; i < this->vector.size(); ++i) {
				c.vector[i] = this->vector[i] + d.vector[i];
			}
			return c;
		}
		else
		{
			Vector d;
			d.vector = vector;
			d.vector.resize(b.vector.size());
			Vector c;
			c.vector.resize(b.vector.size());
			for (int i = 0; i < b.vector.size(); ++i) {
				c.vector[i] = d.vector[i] + b.vector[i];
			}
			return c;
		}
	};
};

int main() {
	Vector a = {3,2,1};
	Vector b = { 1,2,7,19 };
	Vector c = a + b;
	c.cout();
	a.cout();
	b.cout();
}

