#include <QtTest/QtTest>

/*LibStevi, or the Stereo Vision Library, is a collection of utilities for 3D computer vision.

Copyright (C) 2023  Paragon<french.paragon@gmail.com>

This program is free software: you can redistribute it and/or modify
it under the terms of the GNU General Public License as published by
the Free Software Foundation, either version 3 of the License, or
(at your option) any later version.

This program is distributed in the hope that it will be useful,
but WITHOUT ANY WARRANTY; without even the implied warranty of
MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
GNU General Public License for more details.

You should have received a copy of the GNU General Public License
along with this program.  If not, see <https://www.gnu.org/licenses/>.
 */

#include "interpolation/downsampling.h"
#include "interpolation/interpolation.h"

#include <MultidimArrays/MultidimArrays.h>

#include <iostream>
#include <random>
#include <optional>

using namespace StereoVision;

class TestInterpolationAlgorithms: public QObject
{

    Q_OBJECT
private Q_SLOTS:

    void initTestCase();

    void testPollingDownsampling();
    void testValueInterpolation();

private:
    std::default_random_engine re;

};


void TestInterpolationAlgorithms::initTestCase() {
    //srand((unsigned int) time(nullptr));
    std::random_device rd;
    re.seed(rd());
}

void TestInterpolationAlgorithms::testPollingDownsampling() {

    Multidim::Array<float,3> empty1;
    Multidim::Array<float,2> empty2;
    Multidim::Array<int,3> empty3;
    Multidim::Array<int,2> empty4;
    Multidim::Array<bool,3> empty5;
    Multidim::Array<bool,2> empty6;

    QVERIFY(empty1.empty() and empty2.empty() and empty3.empty() and
            empty4.empty() and empty5.empty() and empty6.empty());

    Interpolation::DownSampleWindows window(2);

    Multidim::Array<float,3> emptyDownsampled1 = Interpolation::averagePoolingDownsample<float, float>(empty1, window);
    Multidim::Array<float,2> emptyDownsampled2 = Interpolation::averagePoolingDownsample<float, float>(empty2, window);
    Multidim::Array<int,3> emptyDownsampled3 = Interpolation::averagePoolingDownsample<int, int>(empty3, window);
    Multidim::Array<int,2> emptyDownsampled4 = Interpolation::averagePoolingDownsample<int, int>(empty4, window);
    Multidim::Array<bool,3> emptyDownsampled5 = Interpolation::maxPoolingDownsample<bool, bool>(empty5, window);
    Multidim::Array<bool,2> emptyDownsampled6 = Interpolation::maxPoolingDownsample<bool, bool>(empty6, window);

    QVERIFY(emptyDownsampled1.empty() and emptyDownsampled2.empty() and emptyDownsampled3.empty() and
            emptyDownsampled4.empty() and emptyDownsampled5.empty() and emptyDownsampled6.empty());

    Multidim::Array<float,3> testData1(4,4,3);
    Multidim::Array<float,2> testData2(4,4);
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            for (int c = 0; c < 3; c++) {
                testData1.atUnchecked(i,j,c) = c+1;
            }
            testData2.atUnchecked(i,j) = 42;
        }
    }

    Multidim::Array<float,3> testDownsampled1 = Interpolation::averagePoolingDownsample<float, float>(testData1, window);
    Multidim::Array<float,2> testDownsampled2 = Interpolation::averagePoolingDownsample<float, float>(testData2, window);

    QCOMPARE(testDownsampled1.shape()[0], 2);
    QCOMPARE(testDownsampled1.shape()[1], 2);
    QCOMPARE(testDownsampled1.shape()[2], 3);

    QCOMPARE(testDownsampled2.shape()[0], 2);
    QCOMPARE(testDownsampled2.shape()[1], 2);

    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
            for (int c = 0; c < 3; c++) {
                QCOMPARE(testDownsampled1.valueUnchecked(i,j,c), c+1);
            }
            QCOMPARE(testData2.valueUnchecked(i,j), 42);
        }
    }

    Multidim::Array<bool,3> testData3(4,4,3);
    Multidim::Array<bool,2> testData4(4,4);
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            for (int c = 0; c < 3; c++) {
                testData3.atUnchecked(i,j,c) = i >= 3 or j >= 3;
            }
            testData4.atUnchecked(i,j) = i >= 3 or j >= 3;
        }
    }

    Multidim::Array<bool,3> testDownsampled3 = Interpolation::maxPoolingDownsample<bool, bool>(testData3, window);
    Multidim::Array<bool,2> testDownsampled4 = Interpolation::maxPoolingDownsample<bool, bool>(testData4, window);

    QCOMPARE(testDownsampled3.shape()[0], 2);
    QCOMPARE(testDownsampled3.shape()[1], 2);
    QCOMPARE(testDownsampled3.shape()[2], 3);

    QCOMPARE(testDownsampled4.shape()[0], 2);
    QCOMPARE(testDownsampled4.shape()[1], 2);

    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 2; j++) {
            for (int c = 0; c < 3; c++) {
                QCOMPARE(testDownsampled3.valueUnchecked(i,j,c), i >= 1 or j >= 1);
            }
            QCOMPARE(testDownsampled4.valueUnchecked(i,j), i >= 1 or j >= 1);
        }
    }

}

void TestInterpolationAlgorithms::testValueInterpolation() {

    std::uniform_real_distribution<float> dist(-1,1);

    //2D interpolation with basic kernel

    for (int i = 0; i < 10; i++) {
        Multidim::Array<float,2> test(2,2);
        float interpolated = 0;

        for (int i = 0; i < 2; i++) {
            for (int j = 0; j < 2; j++) {
                float val = dist(re);
                interpolated += 0.25*val;
                test.atUnchecked(i,j) = val;
            }
        }

        float val = Interpolation::interpolateValue<2, float, Interpolation::pyramidFunction<float, 2>, 0>(test, {0.5,0.5});

        QCOMPARE(val, interpolated);
    }

}


QTEST_MAIN(TestInterpolationAlgorithms)
#include "testInterpolation.moc"
