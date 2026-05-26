// Fill out your copyright notice in the Description page of Project Settings.

#pragma once

#include "CoreMinimal.h"
#include "GameFramework/Actor.h"
#include "MNISTNNEActor.generated.h"

class UNNEModelData;

UCLASS()
class NNE_TEST_API AMNISTNNEActor : public AActor
{
	GENERATED_BODY()
	
public:	
	// Sets default values for this actor's properties
	AMNISTNNEActor();
	UFUNCTION(BlueprintCallable, Category = "MNIST")
	bool PredictFrom28x28(const TArray<float>& InPixels, int32& OutDigit, float& OutScore);

	UFUNCTION(BlueprintCallable, Category = "MNIST")
	void RunDebugTest();

protected:
	// Called when the game starts or when spawned
	virtual void BeginPlay() override;

public:	
	UPROPERTY(EditAnywhere, Category = "NNE")
	TObjectPtr<UNNEModelData> MNISTModel;

};
